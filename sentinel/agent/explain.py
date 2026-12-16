"""Explain an incident in plain English: an LLM (Gemini or Groq) if a key is set, else a template.

Guardrails (the LLM explains, it never decides):
- the action is decided BEFORE this runs and is passed in as a fact; the LLM cannot change it
- temperature 0 + JSON output with exactly three string fields, each length-capped
- any failure (no key, timeout, HTTP error, bad JSON, missing field) -> template fallback,
  so the agent never blocks on the network
"""

import json
import logging
import urllib.request

# Create a logger for this module.
# It records problems when the Groq explanation fails.
log = logging.getLogger(__name__)

# Groq's API endpoint for chat completions.
# Both providers speak the OpenAI chat-completions format, so one code path serves both.
PROVIDERS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
}

# The three fields that every explanation must contain.
FIELDS = ("summary", "root_cause", "next_step")

# Maximum number of characters allowed in each generated field.
# This prevents excessively long explanations.
MAX_CHARS = 600

# Instructions sent to the LLM as the system message.
# The LLM must explain only the supplied facts and must not change the
# action already selected by SentinelAI's deterministic policy.
# It must return exactly three string fields in JSON format.
SYSTEM = (
    "You are an ML monitoring assistant for a credit-card fraud model. You explain incidents "
    "to an on-call engineer. Use ONLY the facts given. The action was already decided by a "
    "deterministic policy: explain it, never change or question it. Reply with a JSON object "
    'with exactly these string keys: "summary" (1-2 sentences, what happened), '
    '"root_cause" (most likely cause, citing the detector numbers), '
    '"next_step" (what the engineer should do now, consistent with the action).'
)


def template_explanation(incident: dict) -> dict:
    """Generate an explanation locally without calling an external LLM.

    This is the fallback when Groq is unavailable or its response is invalid.
    """
    # Get retraining information from the incident.
    # If the incident has no retraining result, use an empty dictionary.
    rt = incident.get("retrain") or {}

    # If retraining completed, explain whether the challenger model was promoted.
    if rt.get("status") == "done":
        # A challenger is promoted only if it passes the promotion gate.
        verdict = "promoted" if rt.get("promoted") else "rejected by the promotion gate"

        # Compare the challenger model's ROC-AUC with the champion's ROC-AUC.
        # This tells the engineer why the challenger was accepted or rejected.
        step = (f"Challenger ROC-AUC {rt['challenger_roc_auc']} vs champion "
                f"{rt['champion_roc_auc']}: {verdict}.")
    else:
        # If retraining did not complete, select a next step based on the action.
        # For example, a data-quality incident requires fixing the data pipeline,
        # not immediately retraining the model.
        step = {"monitor": "Keep monitoring.", "alert": "Notify the owning team.",
                "data_quality_incident": "Fix the upstream data job before any retraining.",
                }.get(incident["action"], "Review the incident.")

    # Return a structured explanation.
    # The source field tells us that this explanation came from the template,
    # rather than from Groq.
    return {
        "summary": f"Severity {incident['severity']['level']}: action '{incident['action']}'.",
        "root_cause": incident["assessment"],
        "next_step": f"{incident['reason']}. {step}",
        "source": "template",
    }


def _facts(incident: dict) -> dict:
    """Extract only the incident fields that the LLM is allowed to see."""

    # Allowlist of relevant incident information.
    # This avoids sending the entire incident object to the external API.
    keep = ("scenario", "severity", "assessment", "action", "reason", "retrain",
            "model_version_before", "model_version_after")

    # Build a smaller dictionary containing only the allowed fields.
    return {k: incident.get(k) for k in keep}


# JSON schema of the reply: exactly three strings (Gemini enforces it; Groq gets JSON mode).
REPLY_SCHEMA = {
    "name": "incident_explanation",
    "schema": {
        "type": "object",
        "properties": {f: {"type": "string"} for f in ("summary", "root_cause", "next_step")},
        "required": ["summary", "root_cause", "next_step"],
    },
}


def pick_llm(settings) -> tuple[str | None, str | None, str]:
    """(provider, api_key, model) from Settings: Gemini if its key is set, else Groq, else none."""
    if settings.gemini_api_key:
        return "gemini", settings.gemini_api_key, settings.gemini_model
    if settings.groq_api_key:
        return "groq", settings.groq_api_key, settings.groq_model
    return None, None, ""


def explain(incident: dict, api_key: str | None, model: str, timeout_s: float = 8.0,
            provider: str = "groq") -> dict:
    """Explain an incident using Groq, falling back to a local template.

    The action is already decided before this function is called.
    This function only converts the incident facts into readable language.
    """
    # If no Groq API key is configured, do not make a network request.
    # Return the local explanation immediately.
    if not api_key:
        return template_explanation(incident)

    # Prepare the request body for Groq's chat completion API.
    body = {
        # Select the Groq model passed into this function.
        "model": model,

        # Temperature 0 makes the response more deterministic.
        "temperature": 0,
        # Gemini 3 models "think" before answering; low keeps the reply within the timeout.
        **({"reasoning_effort": "low"} if provider == "gemini" else {}),

        # Ask the API to return a JSON object instead of ordinary text.
        "response_format": ({"type": "json_schema", "json_schema": REPLY_SCHEMA}
                            if provider == "gemini" else {"type": "json_object"}),

        # Provide instructions and the actual incident facts.
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(_facts(incident), default=str)},
        ],
    }

    # Build an HTTP POST request to Groq.
    req = urllib.request.Request(
        PROVIDERS[provider], data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                 "User-Agent": "sentinelai/0.2"})
    try:
        # Send the request and wait for a response.
        # timeout_s limits how long the agent waits for Groq.
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:

            # Read the HTTP response and decode its JSON structure.
            # Extract the LLM-generated text from the first choice.
            content = json.loads(resp.read())["choices"][0]["message"]["content"]

        # The content itself should be a JSON string.
        # Decode it into a Python dictionary.
        out = json.loads(content)

        # Validate the response:
        # 1. All three required fields must exist.
        # 2. Every field must contain a string.
        # 3. No field can be empty or consist only of whitespace.
        if not all(isinstance(out.get(f), str) and out[f].strip() for f in FIELDS):
            raise ValueError(f"LLM reply missing fields: {list(out)}")

        # Return only the three approved fields.
        # strip() removes surrounding whitespace.
        # [:MAX_CHARS] limits each field to 600 characters.
        # The source field identifies which Groq model generated the explanation.
        return {**{f: out[f].strip()[:MAX_CHARS] for f in FIELDS}, "source": f"{provider}:{model}"}

    except Exception as e:  # network, HTTP, JSON, schema: never block the agent
        # Catch failures such as:
        # - Network errors or timeouts
        # - HTTP errors from Groq
        # - Invalid JSON responses
        # - Missing or incorrectly typed fields
        #
        # Log the failure for debugging, including the traceback.
        log.warning("%s explanation failed (%s); using template", provider, e, exc_info=True)

        # Return a local explanation instead.
        # This ensures that an external API failure does not stop the agent.
        return template_explanation(incident)