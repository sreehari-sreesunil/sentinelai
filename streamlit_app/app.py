"""SentinelAI Streamlit UI: inject drift, watch the detectors and the agent, browse incidents.

It is a thin client: every number comes from the SentinelAI API (SENTINEL_API_URL), so the
same app works against the laptop (http://localhost:8000) or the live Railway deploy.

Run:  streamlit run streamlit_app/app.py
"""

import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("SENTINEL_API_URL",
                         "https://sentinelai-production-76e30aec.up.railway.app").rstrip("/")
SCENARIOS = {
    "none": "No drift (clean traffic)",
    "covariate_shift": "Covariate shift: 5 key features move",
    "scale_change": "Scale change: feature spread x2",
    "feature_corruption": "Broken pipeline: Amount stuck at 0",
    "prior_shift": "Fraud wave: 10% fraud",
    "concept_drift": "New fraud pattern: labels change, inputs don't",
}
LEVEL_COLOR = {"none": "green", "low": "green", "medium": "orange", "high": "red",
               "critical": "red"}

st.set_page_config(page_title="SentinelAI", page_icon="🛡️", layout="wide")


def api(path: str, body: dict | None = None, timeout: float = 120):
    r = (requests.post(f"{API_URL}{path}", json=body, timeout=timeout) if body is not None
         else requests.get(f"{API_URL}{path}", timeout=timeout))
    r.raise_for_status()
    return r.json()


# ---- header -------------------------------------------------------------------------------
st.title("🛡️ SentinelAI")
st.caption("A fraud model that watches itself: drift detection + a LangGraph agent that "
           "diagnoses, decides, retrains and promotes.")
try:
    health = api("/health", timeout=15)
    c1, c2, c3 = st.columns(3)
    c1.metric("API", health["status"])
    c2.metric("Model", health["model_name"])
    c3.metric("Champion version", f"v{health['model_version']}")
except requests.RequestException as e:
    st.error(f"API unreachable at {API_URL}: {e}")
    st.stop()

tab_agent, tab_live, tab_hist = st.tabs(["Inject drift + agent", "Live drift", "Incidents"])

# ---- 1. inject drift, run the agent ----------------------------------------------------
with tab_agent:
    scenario = st.selectbox("Drift scenario", list(SCENARIOS), format_func=SCENARIOS.get,
                            index=5)
    n_rows = st.slider("Window size (labelled holdout rows)", 1000, 10_000, 10_000, 1000)
    if st.button("Inject drift and run the agent", type="primary"):
        body = {"scenario": scenario, "n_rows": n_rows, "seed": 42}
        with st.spinner("Detectors running..."):
            sim = api("/drift/simulate", body)
        with st.spinner("Agent: diagnose → assess → decide → execute → report..."):
            inc = api("/agent/run", body)

        sev = inc["severity"]
        st.subheader("Agent decision")
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f"**Severity**  \n:{LEVEL_COLOR[sev['level']]}[{sev['level'].upper()}] "
                    f"({sev['score']:.2f})")
        c2.metric("Action", inc["action"])
        c3.metric("Model version", f"v{inc['model_version_after']}",
                  delta=None if inc["model_version_after"] == inc["model_version_before"]
                  else f"promoted from v{inc['model_version_before']}")
        rt = inc.get("retrain") or {}
        if rt.get("status") == "done":
            c4.metric("Challenger ROC-AUC", f"{rt['challenger_roc_auc']:.4f}",
                      delta=f"{rt['relative_gain']:+.1%} vs champion")
        st.info(f"**Why:** {inc['reason']}")
        ex = inc.get("explanation")
        if ex:
            st.markdown(f"**Explanation** ({ex['source']})  \n{ex['summary']}  \n"
                        f"*Cause:* {ex['root_cause']}  \n*Next step:* {ex['next_step']}")
        if rt.get("status") == "done":
            st.caption("Promotion gate: challenger must beat the champion by ≥ 0.5% ROC-AUC on "
                       "the newest 30% of the window.")
            st.bar_chart(pd.DataFrame(
                {"ROC-AUC": [rt["champion_roc_auc"], rt["challenger_roc_auc"]]},
                index=["champion", "challenger"]))

        st.subheader("What each detector saw")
        perf = sim.get("performance") or {}
        st.dataframe(pd.DataFrame([
            {"detector": "PSI / KS (per feature)", "fired": bool(sim["drifted_features"]),
             "detail": ", ".join(sim["drifted_features"]) or "no feature drifted"},
            {"detector": "IsolationForest", "fired": sim["multivariate"]["drifted"],
             "detail": f"anomaly rate {sim['multivariate']['rate_ratio']:.2f}x normal"},
            {"detector": "ADWIN (prediction stream)", "fired": sim["prediction_change"],
             "detail": "fraud-probability stream"},
            {"detector": "Performance (labels)", "fired": perf.get("status") == "degraded",
             "detail": (f"ROC-AUC {perf['roc_auc']:.3f} vs baseline {perf['baseline_roc_auc']:.3f}"
                        if perf.get("roc_auc") else str(perf.get("status")))},
        ]), hide_index=True, width="stretch")
        feats = pd.DataFrame(sim["features"]).sort_values("psi", ascending=False)
        st.caption("PSI per feature (≥ 0.2 = drift)")
        st.bar_chart(feats.set_index("feature")["psi"].head(12))

# ---- 2. live drift on real predictions -------------------------------------------------
with tab_live:
    st.write("Drift of the most recent real `/predict` calls vs the reference (no labels).")
    last_n = st.number_input("Last N predictions", 50, 20_000, 1000, 50)
    if st.button("Check live drift"):
        rep = api(f"/drift/report?last_n={int(last_n)}")
        if rep.get("status") != "ok":
            st.warning(f"{rep.get('status')}: send at least 50 predictions to /predict first.")
        else:
            st.metric("Severity", rep["severity"]["level"], help=f"score {rep['severity']['score']}")
            st.write("Drifted features:", rep["drifted_features"] or "none")

# ---- 3. incident history ---------------------------------------------------------------
with tab_hist:
    rows = api("/incidents?last_n=50")
    if not rows:
        st.write("No incidents yet: run the agent in the first tab.")
    else:
        st.dataframe(pd.DataFrame([{
            "time (UTC)": r["ts"][:19].replace("T", " "), "scenario": r["scenario"],
            "severity": r["severity"]["level"], "action": r["action"],
            "model": f"v{r['model_version_before']} → v{r['model_version_after']}",
            "reason": r["reason"]} for r in reversed(rows)]),
            hide_index=True, width="stretch")

st.caption(f"API: {API_URL} · [API docs]({API_URL}/docs) · [metrics]({API_URL}/metrics/)")
