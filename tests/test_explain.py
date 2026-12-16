"""LLM explanations: template without a key, and any LLM failure falls back to the template."""

import json

from sentinel.agent import explain as ex

INCIDENT = {"scenario": "concept_drift", "severity": {"level": "high", "score": 0.76},
            "assessment": "window ROC-AUC 0.79 vs baseline 0.98", "action": "retrain",
            "reason": "ROC-AUC fell 17%", "retrain": None,
            "model_version_before": "1", "model_version_after": "1"}


def test_no_key_uses_template():
    out = ex.explain(INCIDENT, api_key=None, model="m")
    assert out["source"] == "template" and "retrain" in out["summary"]


def test_llm_error_falls_back_to_template(monkeypatch):
    def boom(*a, **k):
        raise TimeoutError("network down")
    monkeypatch.setattr(ex.urllib.request, "urlopen", boom)
    assert ex.explain(INCIDENT, api_key="k", model="m")["source"] == "template"


def test_llm_reply_is_validated_and_capped(monkeypatch):
    reply = {"summary": "x" * 5000, "root_cause": "labels changed", "next_step": "retrain"}

    class Resp:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]})

    monkeypatch.setattr(ex.urllib.request, "urlopen", lambda *a, **k: Resp())
    out = ex.explain(INCIDENT, api_key="k", model="m")
    assert out["source"] == "groq:m" and len(out["summary"]) == ex.MAX_CHARS


def test_gemini_preferred_when_its_key_is_set():
    from sentinel.config import Settings
    assert ex.pick_llm(Settings(gemini_api_key="g", groq_api_key="q"))[0] == "gemini"
    # explicit None: your real .env key must not leak into the test
    assert ex.pick_llm(Settings(gemini_api_key=None, groq_api_key="q"))[0] == "groq"
    assert ex.pick_llm(Settings(gemini_api_key=None, groq_api_key=None))[0] is None
