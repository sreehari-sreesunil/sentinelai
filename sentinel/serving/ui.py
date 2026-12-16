"""One-page dashboard served at "/" (Streamlit was cut, ADR 0008).

Plain HTML + a little JavaScript that calls the API's own endpoints, so it needs no extra
service, no build step and no new dependency. Kept as a Python string so `pip install .`
ships it without package-data configuration.
"""

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SentinelAI</title>
<style>
  :root { --bg:#0f1419; --card:#182029; --line:#2a3542; --text:#e6edf3; --muted:#8b98a5;
          --ok:#3fb950; --low:#9fb83f; --medium:#d29922; --high:#f0883e; --critical:#f85149;
          --accent:#58a6ff; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
         background:var(--bg); color:var(--text); }
  header { padding:20px 28px; border-bottom:1px solid var(--line); display:flex;
           align-items:center; gap:16px; flex-wrap:wrap; }
  h1 { font-size:20px; margin:0; }
  .sub { color:var(--muted); font-size:13px; }
  .pill { padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600;
          background:var(--line); }
  main { padding:24px 28px; max-width:1200px; margin:0 auto; display:grid; gap:20px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px; }
  .card h2 { font-size:14px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted);
             margin:0 0 12px; }
  .scen { display:grid; grid-template-columns:repeat(auto-fill,minmax(180px,1fr)); gap:10px; }
  button { background:#21303f; color:var(--text); border:1px solid var(--line); border-radius:8px;
           padding:10px 12px; text-align:left; cursor:pointer; font:inherit; }
  button:hover { border-color:var(--accent); }
  button:disabled { opacity:.5; cursor:wait; }
  button b { display:block; font-size:14px; }
  button span { color:var(--muted); font-size:12px; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:20px; }
  @media (max-width:800px){ .grid2 { grid-template-columns:1fr; } }
  .kv { display:grid; grid-template-columns:150px 1fr; gap:6px 12px; font-size:14px; }
  .kv div:nth-child(odd) { color:var(--muted); }
  .sev { font-weight:700; text-transform:uppercase; }
  .none{color:var(--ok)} .low{color:var(--low)} .medium{color:var(--medium)}
  .high{color:var(--high)} .critical{color:var(--critical)}
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:7px 8px; border-bottom:1px solid var(--line); }
  th { color:var(--muted); font-weight:500; }
  .yes { color:var(--critical); font-weight:600; } .no { color:var(--muted); }
  .empty { color:var(--muted); font-size:14px; }
  a { color:var(--accent); }
  .flow { color:var(--muted); font-size:13px; margin-top:6px; }
  .inc { border:1px solid var(--line); border-radius:8px; padding:12px 14px; margin:10px 0; }
  .inc h3 { margin:0 0 8px; font-size:15px; }
  .call { font-family:ui-monospace,Consolas,monospace; font-size:12px; color:var(--muted); }
  details pre { white-space:pre-wrap; font-size:12px; color:var(--muted); max-height:300px; overflow:auto; }
</style>
</head>
<body>
<header>
  <div>
    <h1>SentinelAI</h1>
    <div class="sub">Fraud model that watches itself: drift detection + LangGraph agent that retrains and promotes</div>
  </div>
  <span class="pill" id="health">loading...</span>
  <span class="sub" style="margin-left:auto"><a href="/docs">API docs</a> · <a href="/metrics/">metrics</a> · <a href="/incidents">incidents JSON</a></span>
</header>
<main>
  <section class="card">
    <h2>1. Inject drift, let the agent handle it</h2>
    <div class="scen" id="scenarios"></div>
    <div class="flow">Agent: diagnose → assess → decide → (retrain + promotion gate) → report.
      Each run uses a 10,000-row labelled holdout window.</div>
  </section>
  <div class="grid2">
    <section class="card"><h2>2. Agent decision</h2><div id="decision" class="empty">Pick a scenario above.</div></section>
    <section class="card"><h2>3. What each detector saw</h2><div id="detectors" class="empty">-</div></section>
  </div>
  <section class="card"><h2>Incident history</h2><div id="history" class="empty">No incidents yet.</div></section>
  <section class="card">
    <h2>4. AI assistant tools (MCP)</h2>
    <div class="sub" style="margin-bottom:10px">An AI assistant (Claude Desktop, Cursor...) connects to
      <code id="mcpurl"></code> and sees these tools. Click one to call it through the real MCP
      protocol: MCP client → MCP server → this API. Same policy and promotion gate apply.</div>
    <div class="scen" id="mcptools"></div>
    <div id="mcpout" style="margin-top:14px"></div>
  </section>
</main>
<script>
const SCEN = [
  ["none", "No drift", "clean traffic"],
  ["covariate_shift", "Covariate shift", "5 key features move"],
  ["scale_change", "Scale change", "feature spread x2"],
  ["feature_corruption", "Broken pipeline", "Amount stuck at 0"],
  ["prior_shift", "Fraud wave", "10% fraud"],
  ["concept_drift", "New fraud pattern", "labels change, inputs don't"],
];
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const fmt = (x, d=3) => (x === null || x === undefined) ? "-" : Number(x).toFixed(d);

async function health() {
  try {
    const h = await (await fetch("/health")).json();
    $("health").textContent = h.status === "ok" ? `${h.model_name} · champion v${h.model_version}` : h.status;
    $("health").style.background = h.status === "ok" ? "#1f4428" : "#5a1d1d";
  } catch { $("health").textContent = "API unreachable"; }
}

function renderDecision(inc) {
  const sev = inc.severity, rt = inc.retrain;
  let html = `<div class="kv">
    <div>Severity</div><div><span class="sev ${sev.level}">${sev.level}</span> (${fmt(sev.score,2)})</div>
    <div>Action</div><div><b>${esc(inc.action)}</b></div>
    <div>Why</div><div>${esc(inc.reason)}</div>
    <div>Assessment</div><div>${esc(inc.assessment)}</div>
    <div>Model</div><div>v${esc(inc.model_version_before)} → v${esc(inc.model_version_after)}</div>`;
  const ex = inc.explanation;
  if (ex) {
    html += `<div>Explanation</div><div>${esc(ex.summary)}<br><i>Cause:</i> ${esc(ex.root_cause)}
             <br><i>Next:</i> ${esc(ex.next_step)}<br><span class="sub">${esc(ex.source)}</span></div>`;
  }
  if (rt) {
    const verdict = rt.promoted ? '<span class="none">PROMOTED</span>'
                                : '<span class="high">REJECTED by gate (needs ≥ 0.5% gain)</span>';
    html += `<div>Champion ROC-AUC</div><div>${fmt(rt.champion_roc_auc,4)}</div>
             <div>Challenger ROC-AUC</div><div>${fmt(rt.challenger_roc_auc,4)} (${(rt.relative_gain*100).toFixed(1)}%)</div>
             <div>Gate</div><div>${verdict}</div>`;
  }
  $("decision").innerHTML = html + "</div>";
  $("decision").className = "";
}

function renderDetectors(r) {
  const perf = r.performance || {};
  const yes = b => b ? '<span class="yes">fired</span>' : '<span class="no">quiet</span>';
  const top = [...r.features].sort((a,b) => b.psi - a.psi).slice(0, 6);
  $("detectors").className = "";
  $("detectors").innerHTML = `<table>
    <tr><th>Detector</th><th>Verdict</th><th>Detail</th></tr>
    <tr><td>PSI / KS (per feature)</td><td>${yes(r.drifted_features.length)}</td>
        <td>${r.drifted_features.length ? esc(r.drifted_features.join(", ")) : "no feature drifted"}</td></tr>
    <tr><td>IsolationForest</td><td>${yes(r.multivariate.drifted)}</td>
        <td>anomaly rate ${fmt(r.multivariate.rate_ratio,2)}× normal</td></tr>
    <tr><td>ADWIN (predictions)</td><td>${yes(r.prediction_change)}</td><td>fraud-probability stream</td></tr>
    <tr><td>Performance</td><td>${yes(perf.status === "degraded")}</td>
        <td>${perf.roc_auc ? `ROC-AUC ${fmt(perf.roc_auc)} vs ${fmt(perf.baseline_roc_auc)}` : esc(perf.status)}</td></tr>
  </table>
  <table style="margin-top:12px"><tr><th>Top features by PSI</th><th>PSI</th><th>KS D</th><th>Drift</th></tr>
  ${top.map(f => `<tr><td>${f.feature}</td><td>${fmt(f.psi)}</td><td>${fmt(f.ks_stat)}</td><td>${yes(f.drifted)}</td></tr>`).join("")}
  </table>`;
}

async function history() {
  const rows = (await (await fetch("/incidents?last_n=15")).json()).reverse();
  if (!rows.length) return;
  $("history").className = "";
  $("history").innerHTML = `<table><tr><th>Time (UTC)</th><th>Scenario</th><th>Severity</th>
    <th>Action</th><th>Model</th><th>Reason</th></tr>` + rows.map(i => `<tr>
    <td>${esc(i.ts.slice(11,19))}</td><td>${esc(i.scenario)}</td>
    <td class="sev ${i.severity.level}">${i.severity.level}</td><td>${esc(i.action)}</td>
    <td>v${esc(i.model_version_before)} → v${esc(i.model_version_after)}</td><td>${esc(i.reason)}</td></tr>`).join("") + "</table>";
}

async function run(scenario) {
  document.querySelectorAll("button").forEach(b => b.disabled = true);
  $("decision").innerHTML = '<span class="empty">Agent running...</span>';
  const body = JSON.stringify({scenario, n_rows: 10000, seed: 42});
  const opts = {method: "POST", headers: {"Content-Type": "application/json"}, body};
  try {
    const sim = await (await fetch("/drift/simulate", opts)).json();   // detector view
    renderDetectors(sim);
    const inc = await (await fetch("/agent/run", opts)).json();       // agent acts
    renderDecision(inc);
    await Promise.all([history(), health()]);
  } catch (e) {
    $("decision").innerHTML = `<span class="critical">Error: ${esc(e)}</span>`;
  } finally {
    document.querySelectorAll("button").forEach(b => b.disabled = false);
  }
}

$("scenarios").innerHTML = SCEN.map(([k, t, d]) =>
  `<button onclick="run('${k}')"><b>${t}</b><span>${d}</span></button>`).join("");
const MCP_ARGS = {list_incidents: {last_n: 3}, simulate_drift: {scenario: "prior_shift"},
                 run_agent: {scenario: "concept_drift"}, drift_report: {last_n: 1000}, model_health: {}};
async function mcpTools() {
  $("mcpurl").textContent = location.origin + "/mcp/";
  const tools = await (await fetch("/mcp-tools")).json();
  $("mcptools").innerHTML = tools.map(t =>
    `<button onclick="mcpCall('${t.name}')"><b>${t.name}</b><span>${esc((t.description||"").split("\n")[0])}</span></button>`).join("");
}
function incidentCard(i) {
  const rt = i.retrain, ex = i.explanation;
  let gate = "";
  if (rt && rt.status === "done") {
    gate = `<div>Retrain</div><div>champion ${fmt(rt.champion_roc_auc,4)} vs challenger ${fmt(rt.challenger_roc_auc,4)}
      (${(rt.relative_gain*100).toFixed(1)}%): ${rt.promoted ? '<span class="none">PROMOTED</span>' : '<span class="high">rejected by gate</span>'}</div>`;
  }
  return `<div class="inc"><h3>${esc(i.scenario)} · <span class="sev ${i.severity.level}">${i.severity.level}</span>
      <span class="sub">${esc((i.ts||"").slice(0,19).replace("T"," "))} UTC</span></h3><div class="kv">
    <div>Action</div><div><b>${esc(i.action)}</b></div>
    <div>Why</div><div>${esc(i.reason)}</div>
    <div>Evidence</div><div>${esc(i.assessment)}</div>
    <div>Model</div><div>v${esc(i.model_version_before)} → v${esc(i.model_version_after)}</div>
    ${gate}
    ${ex ? `<div>Explanation</div><div>${esc(ex.summary)} ${esc(ex.next_step)} <span class="sub">(${esc(ex.source)})</span></div>` : ""}
  </div></div>`;
}

function driftCard(r) {
  if (r.status && r.status !== "ok") return `<div class="inc">Status: <b>${esc(r.status)}</b> ${r.n_rows !== undefined ? `(${r.n_rows} rows, need ${r.min_rows})` : ""}</div>`;
  const perf = r.performance || {};
  return `<div class="inc"><h3>Drift report${r.scenario ? " · " + esc(r.scenario) : ""} ·
      <span class="sev ${r.severity.level}">${r.severity.level}</span> (${fmt(r.severity.score,2)})</h3><div class="kv">
    <div>Rows checked</div><div>${r.n_rows}</div>
    <div>Drifted features</div><div>${r.drifted_features.length ? esc(r.drifted_features.join(", ")) : "none"}</div>
    <div>IsolationForest</div><div>${fmt(r.multivariate.rate_ratio,2)}× normal anomaly rate${r.multivariate.drifted ? " (fired)" : ""}</div>
    <div>ADWIN</div><div>${r.prediction_change ? "prediction stream shifted" : "stable"}</div>
    <div>Performance</div><div>${perf.roc_auc ? `ROC-AUC ${fmt(perf.roc_auc)} vs ${fmt(perf.baseline_roc_auc)} (${esc(perf.status)})` : esc(perf.status || "no labels")}</div>
  </div></div>`;
}

function mcpReport(tool, res) {
  if (res && res.detail) return `<div class="inc critical">Error: ${esc(JSON.stringify(res.detail))}</div>`;
  if (tool === "model_health") return `<div class="inc"><h3>Model health</h3><div class="kv">
      <div>Status</div><div class="${res.status === "ok" ? "none" : "critical"}"><b>${esc(res.status)}</b></div>
      <div>Model</div><div>${esc(res.model_name)}</div><div>Champion</div><div>v${esc(res.model_version)}</div></div></div>`;
  if (tool === "list_incidents") return res.length ? res.slice().reverse().map(incidentCard).join("") : '<div class="empty">No incidents yet.</div>';
  if (tool === "run_agent") return incidentCard(res);
  return driftCard(res);   // simulate_drift, drift_report
}

async function mcpCall(tool) {
  const args = MCP_ARGS[tool] || {};
  const call = `<div class="call">AI called tool <b>${tool}</b>(${esc(JSON.stringify(args))}) via MCP</div>`;
  $("mcpout").innerHTML = call + '<div class="empty">running...</div>';
  const r = await fetch("/mcp-call", {method: "POST", headers: {"Content-Type": "application/json"},
                                      body: JSON.stringify({tool, arguments: args})});
  const data = await r.json();
  const res = data.result ?? data;
  $("mcpout").innerHTML = call + mcpReport(tool, res) +
    `<details><summary class="sub">Raw MCP response (what the AI receives)</summary><pre>${esc(JSON.stringify(res, null, 2))}</pre></details>`;
  history(); health();
}
health(); history(); mcpTools();
</script>
</body>
</html>
"""
