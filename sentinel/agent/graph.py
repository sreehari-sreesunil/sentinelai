
r"""The Sentinel agent as a LangGraph state machine.

  diagnose -> assess -> decide --(retrain)--> execute -> report
                               \--(anything else)------------> report

Every node is a plain function: state in, partial state out. LangGraph runs them in order,
merges the outputs into the state, and follows the conditional edge after "decide".
The agent EXPLAINS with templates (an LLM could word it nicer); the POLICY decides.
"""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from sentinel.agent.explain import explain
from sentinel.agent.policy import decide, stuck_features
from sentinel.agent.retrain import retrain_and_compare
from sentinel.drift.engine import DriftEngine

# ---------------------------------------------------------
# AGENT STATE
# ---------------------------------------------------------

class AgentState(TypedDict, total=False):
    """
    Defines the shared information passed between LangGraph nodes.

    Think of this as a shared notebook for the agent.

    Each node reads information it needs and returns new information.
    LangGraph merges that returned information into the shared state.

    total=False means all fields are optional. A node only needs to
    return the fields it creates or updates.
    """

    window: pd.DataFrame          # Current batch of transactions, with labels if available
    scenario: str                 # Name of the drift scenario being demonstrated
    report: dict                  # Output from the drift engine
    stuck: list[str]              # Features that appear stuck or constant
    assessment: str               # Human-readable explanation of what happened
    action: str                   # Action selected by the policy: retrain, monitor, etc.
    reason: str                   # Explanation for the selected action
    retrain: dict                 # Results of retraining and model comparison
    model_version_before: str     # Model version before the agent takes action
    model_version_after: str      # Model version after the action
    incident: dict                # Final incident record saved to the log


# SENTINEL AGENT

class Sentinel:
    """
    Main agent class.

    Holds the components needed by the graph:
    - DriftEngine: detects changes in incoming transactions.
    - store: manages the current model and its versions.
    - reference: historical transactions used as the baseline.
    - predict: function that generates fraud probabilities.
    - ref_probs: historical fraud probabilities used to warm up ADWIN.
    - incident_log: file where the agent records its decisions.

    The graph connects the individual node functions into one workflow.
    """

    def __init__(self, engine: DriftEngine, store, reference: pd.DataFrame, predict,
                 ref_probs, incident_log: Path, train_base: pd.DataFrame | None = None,
                 explainer=None):

        # Save the components so all node functions can access them.
        # self means these values belong to this particular Sentinel instance.
        self.engine, self.store, self.reference = engine, store, reference
        self.predict, self.ref_probs, self.incident_log = predict, ref_probs, incident_log
        # Data the challenger is retrained on (a train sample); falls back to the reference.
        self.train_base = reference if train_base is None else train_base
        # explainer(incident) -> {"summary", "root_cause", "next_step", "source"}.
        # Default: no LLM key -> template text (see sentinel/agent/explain.py).
        self.explainer = explainer or (lambda inc: explain(inc, api_key=None, model=""))

        # Build and compile the LangGraph workflow.
        # This connects the nodes and defines the execution order.
        self.graph = self._build()

    # NODE 1: DIAGNOSE
    def diagnose(self, state: AgentState) -> AgentState:
        """
        Examine the incoming transaction window.

        Runs all drift detectors and checks for stuck features.
        Returns the drift report and the model version before any action.
        """

        # Get the incoming transaction window from the shared state.
        w = state["window"]

        # Reset ADWIN and warm it up using historical fraud probabilities.
        # This gives ADWIN a fresh normal prediction stream for this run.
        self.engine.warm_up(self.ref_probs)

        # Extract actual fraud labels if the DataFrame contains "Class".
        # If the column does not exist, get() returns None.
        # Without labels, actual model performance cannot be evaluated.
        y_true = w.get("Class")

        # Run the drift engine.
        #
        # w                 = incoming transaction features.
        # self.predict(w)   = model's predicted fraud probabilities.
        # y_true            = actual fraud labels, if available.
        #
        # to_dict() converts the DriftReport into a regular dictionary
        # so its results can be passed through the agent state.
        report = self.engine.evaluate(w, y_prob=self.predict(w), y_true=y_true).to_dict()

        # Check whether any features appear stuck.
        # Example: if Amount is always zero because of a broken
        # data pipeline, this function may identify it.
        #
        # Also capture the currently active model version.
        # We need this later to determine whether a new model was promoted.
        return {"report": report, "stuck": stuck_features(self.reference, w, self.engine.features),
                "model_version_before": self.store.version}

    # NODE 2: ASSESS
    def assess(self, state: AgentState) -> AgentState:
        """
        Convert technical detector results into a readable assessment.

        This node explains what happened.
        It does not decide what action should be taken.
        """

        # Get the drift report generated by the diagnose node.
        r = state["report"]

        # Get performance information.
        # If performance is unavailable, use an empty dictionary.
        perf = r.get("performance") or {}

        # Start the explanation with the overall severity.
        # Example: severity high (0.72).
        parts = [f"severity {r['severity']['level']} ({r['severity']['score']})"]

        # If PSI or KS detected feature drift, list the affected features.
        # Example: Amount and V14 distributions have changed.
        if r["drifted_features"]:
            parts.append(f"drifted features: {', '.join(r['drifted_features'])}")

        # Explain if Isolation Forest found an unusually high number
        # of abnormal transaction patterns.
        # Example: anomaly rate is 3 times higher than normal.
        if r["multivariate"]["drifted"]:
            parts.append(f"anomaly rate {r['multivariate']['rate_ratio']:.1f}x normal")

        # Explain if ADWIN detected a change in the prediction stream.
        if r["prediction_change"]:
            parts.append("prediction stream shifted (ADWIN)")

        # If ROC-AUC is available, compare current window performance
        # with the historical baseline.
        # This helps explain whether fraud detection quality has changed.
        if perf.get("roc_auc") is not None:
            parts.append(f"window ROC-AUC {perf['roc_auc']:.3f} vs baseline {perf['baseline_roc_auc']:.3f}")

        # Include features that appear stuck.
        # These can indicate an upstream data collection or processing problem.
        if state["stuck"]:
            parts.append(f"stuck features: {', '.join(state['stuck'])}")

        # Join all explanation parts into one readable sentence.
        # Example:
        # "severity high (0.72); drifted features: Amount, V14;
        #  anomaly rate 3.0x normal"
        return {"assessment": "; ".join(parts)}

    # NODE 3: DECIDE
    def decide(self, state: AgentState) -> AgentState:
        """
        Ask the deterministic policy which action should be taken.

        The policy uses the drift report and stuck-feature information.
        It returns an action and the reason for that action.

        The agent does not independently invent the decision.
        """

        # Pass the technical findings to the policy function.
        # decide() returns two values:
        # action = what Sentinel should do.
        # reason = why that action was selected.
        action, reason = decide(state["report"], state["stuck"])

        # Add the selected action and its explanation to the shared state.
        return {"action": action, "reason": reason}

    # NODE 4: EXECUTE
    def execute(self, state: AgentState) -> AgentState:
        """
        Execute the retraining workflow when the policy requests it.

        Train a candidate model, compare it with the existing model,
        and promote it only if the comparison allows promotion.
        """

        # Get the incoming transaction window.
        w = state["window"]

        # Retrain and compare using the historical reference and
        # the incoming window.
        #
        # w.columns.intersection(self.reference.columns):
        # Select only columns that exist in both datasets.
        # This ensures the reference data and current data have
        # compatible columns for the retraining process.
        #
        # retrain_and_compare() trains a candidate model and evaluates
        # whether it should replace the currently active model.
        base = self.train_base[w.columns.intersection(self.train_base.columns)]
        result = retrain_and_compare(base, w, self.predict)

        # Remove the trained model object from the result dictionary.
        # pop() returns the model and removes the "model" entry.
        # The model object itself is needed for promotion, but should
        # not be included in the final JSON incident record.
        model = result.pop("model", None)

        # Read the currently active model version.
        # Initially, this will usually be the same version captured
        # during the diagnose node.
        after = self.store.version

        # Promote the candidate only when:
        # 1. The comparison result explicitly allows promotion.
        # 2. A trained model object is available.
        if result.get("promote") and model is not None:

            # Replace the active model with the candidate model.
            # The store handles the actual promotion operation.
            after = self.store.promote(model, result)

        # Determine whether the active model version actually changed.
        # True means a new model was successfully promoted.
        # False means the previous model remains active.
        result["promoted"] = after != state["model_version_before"]

        # Save the retraining results and final model version.
        return {"retrain": result, "model_version_after": after}

    # NODE 5: REPORT

    def report(self, state: AgentState) -> AgentState:
        """
        Create and persist the final incident record.

        This node runs whether retraining happened or not.
        It records what was detected, what the policy decided,
        and whether the active model version changed.
        """

        # Create a unique incident record.
        incident = {

            # Generate a random incident ID.
            # uuid4() creates a random UUID.
            # hex converts it to hexadecimal characters.
            # [:12] keeps only the first 12 characters.
            "incident_id": uuid.uuid4().hex[:12],

            # Record the current UTC timestamp in ISO 8601 format.
            "ts": datetime.now(UTC).isoformat(),

            # Record which scenario produced this incident, if supplied.
            "scenario": state.get("scenario"),

            # Store the overall severity score and level.
            "severity": state["report"]["severity"],

            # Store the human-readable assessment.
            "assessment": state["assessment"],

            # Store the action selected by the policy.
            "action": state["action"],

            # Store the reason for selecting that action.
            "reason": state["reason"],

            # Include retraining results if retraining was performed.
            # If not, this value will be None.
            "retrain": state.get("retrain"),

            # Record the model version before the agent acted.
            "model_version_before": state["model_version_before"],

            # Record the version after the action.
            # If execution did not happen, retain the original version.
            "model_version_after": state.get("model_version_after", state["model_version_before"]),
        }

        # LLM (or template) explanation, written AFTER the policy decided: it can describe
        # the action, never change it.
        incident["explanation"] = self.explainer(incident)

        # Ensure the incident log's parent directory exists.
        # parents=True creates missing parent directories.
        # exist_ok=True avoids an error if they already exist.
        self.incident_log.parent.mkdir(parents=True, exist_ok=True)

        # Open the incident log in append mode.
        # Every incident is written on a new line.
        # This is JSON Lines (JSONL): one JSON object per line.
        with self.incident_log.open("a", encoding="utf-8") as fh:

            # Convert the incident dictionary into JSON text.
            # "\n" separates this incident from the next one.
            fh.write(json.dumps(incident) + "\n")

        # Return the completed incident record to LangGraph.
        return {"incident": incident}


    # THE LANGGRAPH WORKFLOW

    def _build(self):
        """
        Connect the node functions into a LangGraph state machine.

        Defines the execution order and the conditional route
        after the decide node.
        """

        # Create a graph that uses AgentState as its shared state structure.
        g = StateGraph(AgentState)

        # Register each Python method as a graph node.
        # getattr(self, name) retrieves the corresponding method.
        #
        # For example:
        # name = "diagnose" -> self.diagnose
        # name = "assess"   -> self.assess
        for name in ("diagnose", "assess", "decide", "execute", "report"):
            g.add_node(name, getattr(self, name))

        # Define the starting point.
        # Every agent run begins with the diagnose node.
        g.add_edge(START, "diagnose")

        # After diagnosis, build a readable assessment.
        g.add_edge("diagnose", "assess")

        # After assessment, ask the policy to decide what to do.
        g.add_edge("assess", "decide")

        # Conditional routing:
        #
        # If the policy returns "retrain":
        #     decide -> execute -> report
        #
        # For every other action:
        #     decide -> report
        #
        # This is what makes the workflow a state machine:
        # the next node depends on the action stored in the state.
        g.add_conditional_edges("decide", lambda s: "execute" if s["action"] == "retrain" else "report")

        # After retraining and comparison, always create an incident report.
        g.add_edge("execute", "report")

        # After saving the incident, finish the workflow.
        g.add_edge("report", END)

        # Compile the graph into an executable workflow.
        return g.compile()

    # PUBLIC ENTRY POINT
    def run(self, window: pd.DataFrame, scenario: str | None = None) -> dict[str, Any]:
        """
        Run the complete Sentinel agent workflow.

        window:
            Incoming batch of credit-card transactions.

        scenario:
            Optional name of an injected drift scenario.

        Returns:
            The final incident record produced by the report node.
        """

        # Start the graph with the incoming transaction window
        # and optional scenario name.
        #
        # LangGraph executes the nodes in the order defined in _build().
        # Each node's returned dictionary is merged into the shared state.
        final = self.graph.invoke({"window": window, "scenario": scenario})

        # Return only the final incident record, not the entire internal state.
        return final["incident"]


# READ PREVIOUS INCIDENTS
def read_incidents(path: Path, last_n: int = 20) -> list[dict]:
    """
    Read the most recent incident records from the JSONL log.

    path:
        Location of the incident log file.

    last_n:
        Maximum number of recent incidents to return.
        Defaults to the latest 20.

    Returns:
        A list of incident dictionaries.
    """

    # If the log file does not exist yet, there are no incidents to read.
    if not path.exists():
        return []

    # Read the entire log as text and split it into individual lines.
    # Each line represents one JSON incident.
    lines = path.read_text(encoding="utf-8").splitlines()

    # Select only the last N lines.
    # Ignore empty lines and convert each remaining JSON line
    # back into a Python dictionary using json.loads().
    return [json.loads(x) for x in lines[-last_n:] if x.strip()]
