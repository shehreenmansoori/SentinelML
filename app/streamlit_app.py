"""Interactive Streamlit dashboard for drift monitoring artifacts."""

from __future__ import annotations

import json
import time
from html import escape
from pathlib import Path
from typing import Any

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components


DRIFT_LOG_PATH = Path("reports/drift_log.json")
LLM_REMEDIATION_PATH = Path("reports/llm_remediation.json")
EVIDENTLY_DIR = Path("reports/evidently")
THRESHOLDS_PATH = Path("models/drift_thresholds.json")
N_BATCHES = 30
KS_CRITICAL_VALUE = 0.136
AUTO_PLAY_SECONDS = 0.85
TABLE_HEIGHT = 430

FEATURE_COLS = [
    "credit_score",
    "age",
    "tenure",
    "balance",
    "products_number",
    "estimated_salary",
    "credit_card",
    "active_member",
    "gender_encoded",
    "country_Germany",
    "country_Spain",
]
KS_FEATURES = ["credit_score", "age", "balance", "estimated_salary"]
PSI_FEATURES = [
    "tenure",
    "products_number",
    "credit_card",
    "active_member",
    "gender_encoded",
    "country_Germany",
    "country_Spain",
]

st.set_page_config(
    page_title="Drift Intelligence",
    page_icon="DM",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_theme() -> None:
    """Inject the visual system used by the dashboard.

    Returns:
        None.
    """
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700&display=swap');
:root {
  --dm-bg: #07080d;
  --dm-panel: #10131b;
  --dm-panel-2: #161a24;
  --dm-elevated: #1c212e;
  --dm-border: rgba(150, 165, 205, 0.18);
  --dm-border-strong: rgba(150, 165, 205, 0.32);
  --dm-text: #eef2ff;
  --dm-muted: #8e99b8;
  --dm-green: #27d49b;
  --dm-amber: #f2a93b;
  --dm-red: #f05264;
  --dm-blue: #4ba3ff;
  --dm-purple: #9d86ff;
  --dm-cyan: #34d7e8;
}
.stApp {
  background:
    radial-gradient(circle at 15% 0%, rgba(52, 215, 232, 0.13), transparent 30rem),
    radial-gradient(circle at 85% 8%, rgba(157, 134, 255, 0.13), transparent 34rem),
    linear-gradient(180deg, #090b12 0%, var(--dm-bg) 40%, #05060a 100%);
  color: var(--dm-text);
}
section[data-testid="stSidebar"] {
  background: rgba(12, 15, 22, 0.96) !important;
  border-right: 1px solid var(--dm-border);
}
section[data-testid="stSidebar"] * {
  font-family: "JetBrains Mono", monospace;
}
.block-container {
  padding-top: 1.6rem;
  padding-bottom: 3rem;
}
h1, h2, h3, p, div, span {
  letter-spacing: 0;
}
.dm-shell {
  border: 1px solid var(--dm-border);
  border-radius: 8px;
  background: linear-gradient(180deg, rgba(16, 19, 27, 0.94), rgba(10, 12, 18, 0.94));
  box-shadow: 0 22px 80px rgba(0, 0, 0, 0.3);
  padding: 18px;
}
.dm-hero {
  display: grid;
  grid-template-columns: 1.2fr 0.8fr;
  gap: 18px;
  align-items: stretch;
  margin-bottom: 18px;
}
.dm-title-card, .dm-pulse-card, .dm-card {
  background: rgba(16, 19, 27, 0.86);
  border: 1px solid var(--dm-border);
  border-radius: 8px;
  padding: 18px;
}
.dm-title {
  font-family: "Sora", sans-serif;
  font-size: 40px;
  line-height: 1.05;
  font-weight: 700;
  color: var(--dm-text);
  margin: 0 0 10px;
}
.dm-subtitle {
  color: var(--dm-muted);
  font-family: "Sora", sans-serif;
  font-size: 14px;
  line-height: 1.7;
  max-width: 860px;
}
.dm-micro {
  font-family: "JetBrains Mono", monospace;
  font-size: 11px;
  color: var(--dm-muted);
  letter-spacing: 0.14em;
  text-transform: uppercase;
}
.dm-status-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 16px;
}
.dm-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  border: 1px solid var(--dm-border);
  border-radius: 999px;
  padding: 7px 11px;
  background: rgba(255, 255, 255, 0.035);
  color: var(--dm-text);
  font-family: "JetBrains Mono", monospace;
  font-size: 11px;
}
.dm-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
  background: var(--dm-green);
  box-shadow: 0 0 16px currentColor;
}
.dm-dot.warn { background: var(--dm-amber); }
.dm-dot.alert { background: var(--dm-red); }
.dm-pulse-card {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  min-height: 210px;
}
.dm-score {
  font-family: "Sora", sans-serif;
  font-size: 54px;
  line-height: 1;
  color: var(--dm-cyan);
  font-weight: 700;
}
.dm-score-label {
  color: var(--dm-muted);
  font-family: "JetBrains Mono", monospace;
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.12em;
}
.dm-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}
.dm-kpi {
  background: linear-gradient(180deg, rgba(28, 33, 46, 0.92), rgba(16, 19, 27, 0.92));
  border: 1px solid var(--dm-border);
  border-radius: 8px;
  padding: 14px;
}
.dm-kpi-value {
  font-family: "Sora", sans-serif;
  font-size: 28px;
  font-weight: 700;
  color: var(--dm-text);
}
.dm-kpi-label {
  margin-top: 3px;
  font-family: "JetBrains Mono", monospace;
  font-size: 10px;
  color: var(--dm-muted);
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
.dm-section {
  margin: 24px 0 12px;
  padding-bottom: 7px;
  border-bottom: 1px solid var(--dm-border);
  color: var(--dm-muted);
  font-family: "JetBrains Mono", monospace;
  font-size: 11px;
  letter-spacing: 0.16em;
  text-transform: uppercase;
}
.dm-card {
  margin-bottom: 14px;
}
.dm-feature-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 12px;
}
.dm-tag {
  border-radius: 4px;
  padding: 4px 8px;
  font-family: "JetBrains Mono", monospace;
  font-size: 11px;
  border: 1px solid var(--dm-border);
  background: rgba(255, 255, 255, 0.03);
}
.dm-tag.alert {
  color: #ffc7ce;
  border-color: rgba(240, 82, 100, 0.65);
  background: rgba(240, 82, 100, 0.12);
}
.dm-tag.ok {
  color: #b7f8df;
  border-color: rgba(39, 212, 155, 0.52);
  background: rgba(39, 212, 155, 0.08);
}
.dm-table {
  width: 100%;
  border-collapse: collapse;
  font-family: "JetBrains Mono", monospace;
  font-size: 12px;
}
.dm-table th {
  text-align: left;
  color: var(--dm-muted);
  font-weight: 500;
  padding: 10px 8px;
  border-bottom: 1px solid var(--dm-border);
}
.dm-table td {
  padding: 10px 8px;
  border-bottom: 1px solid rgba(150, 165, 205, 0.1);
}
.dm-remediation {
  border-left: 3px solid var(--dm-purple);
  background: rgba(157, 134, 255, 0.08);
  padding: 14px 16px;
  border-radius: 8px;
  margin-bottom: 10px;
  color: var(--dm-text);
}
.dm-sidebar-card {
  border: 1px solid var(--dm-border);
  background: rgba(255, 255, 255, 0.035);
  border-radius: 8px;
  padding: 12px;
  margin-bottom: 10px;
}
.dm-tech-name {
  font-size: 12px;
  color: var(--dm-text);
  margin-bottom: 3px;
}
.dm-tech-desc {
  font-family: "Sora", sans-serif !important;
  font-size: 11px;
  color: var(--dm-muted);
  line-height: 1.45;
}
@media (max-width: 900px) {
  .dm-hero, .dm-kpi-grid { grid-template-columns: 1fr; }
  .dm-title { font-size: 32px; }
}
</style>
        """,
        unsafe_allow_html=True,
    )


def load_json(path: Path) -> Any | None:
    """Load a JSON artifact safely.

    Args:
        path: JSON file to read.

    Returns:
        Parsed JSON payload, or None if missing or invalid.
    """
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        st.error(f"Corrupted JSON: {path} ({exc})")
    except OSError as exc:
        st.error(f"Could not read {path}: {exc}")
    return None


def get_drift_log() -> list[dict[str, Any]]:
    """Return the drift log from session state or disk.

    Returns:
        List of batch drift results.
    """
    if "drift_log" not in st.session_state:
        payload = load_json(DRIFT_LOG_PATH)
        st.session_state["drift_log"] = payload if isinstance(payload, list) else []
    return st.session_state["drift_log"]


def get_thresholds() -> dict[str, float]:
    """Return detector thresholds from disk or defaults.

    Returns:
        Dictionary containing KS alpha and PSI thresholds.
    """
    payload = load_json(THRESHOLDS_PATH)
    if isinstance(payload, dict):
        return {
            "ks_alpha": float(payload.get("ks_alpha", 0.05)),
            "psi_warn": float(payload.get("psi_warn", 0.10)),
            "psi_alert": float(payload.get("psi_alert", 0.20)),
        }
    return {"ks_alpha": 0.05, "psi_warn": 0.10, "psi_alert": 0.20}


def get_llm_payload() -> dict[str, Any] | None:
    """Return LLM remediation payload from session state or disk.

    Returns:
        LLM remediation payload when available.
    """
    if "llm_result" not in st.session_state:
        payload = load_json(LLM_REMEDIATION_PATH)
        st.session_state["llm_result"] = payload if isinstance(payload, dict) else None
    return st.session_state["llm_result"]


def get_batch_result(drift_log: list[dict[str, Any]], batch_number: int) -> dict[str, Any]:
    """Find a batch result by batch number.

    Args:
        drift_log: List of batch drift results.
        batch_number: Batch number to locate.

    Returns:
        Matching batch result.

    Raises:
        ValueError: If the selected batch is not available.
    """
    for result in drift_log:
        if int(result["batch_number"]) == batch_number:
            return result
    raise ValueError(f"Batch {batch_number} is missing from drift_log.json.")


def classify_batch(result: dict[str, Any]) -> str:
    """Classify a batch as ok, warn, or alert.

    Args:
        result: Batch drift result.

    Returns:
        Status string.
    """
    if result["n_psi_alerted"] > 0 or result["n_ks_drifted"] >= 3:
        return "alert"
    if result["drift_detected"]:
        return "warn"
    return "ok"


def compute_kpis(drift_log: list[dict[str, Any]]) -> dict[str, str]:
    """Compute dashboard KPI values.

    Args:
        drift_log: List of batch drift results.

    Returns:
        KPI mapping for display.
    """
    drifted = [item for item in drift_log if item["drift_detected"]]
    first_drift = drifted[0]["batch_number"] if drifted else "None"
    counts = {feature: 0 for feature in FEATURE_COLS}
    for item in drift_log:
        for feature in item["drifted_features"]:
            counts[feature] = counts.get(feature, 0) + 1
    worst_feature = max(counts, key=counts.get) if drift_log else "None"
    if counts.get(worst_feature, 0) == 0:
        worst_feature = "None"
    return {
        "Batches": str(len(drift_log)),
        "Drifted": str(len(drifted)),
        "First Alert": str(first_drift),
        "Worst Feature": worst_feature,
    }


def max_ks(result: dict[str, Any]) -> float:
    """Return maximum KS statistic in a batch.

    Args:
        result: Batch drift result.

    Returns:
        Maximum KS statistic.
    """
    return max(item["statistic"] for item in result["ks_results"].values())


def max_psi(result: dict[str, Any]) -> float:
    """Return maximum PSI value in a batch.

    Args:
        result: Batch drift result.

    Returns:
        Maximum PSI value.
    """
    return max(item["psi"] for item in result["psi_results"].values())


def render_sidebar(thresholds: dict[str, float]) -> tuple[int, bool]:
    """Render controls and tech stack sidebar.

    Args:
        thresholds: Detector thresholds.

    Returns:
        Selected batch number and autoplay flag.
    """
    st.sidebar.markdown("### Drift Monitor")
    st.sidebar.caption("Production batch playback")
    if "current_batch" not in st.session_state:
        st.session_state["current_batch"] = 1

    batch_number = st.sidebar.slider(
        "Batch",
        min_value=1,
        max_value=N_BATCHES,
        value=int(st.session_state["current_batch"]),
        step=1,
    )
    st.session_state["current_batch"] = int(batch_number)
    auto_play = st.sidebar.toggle("Auto-play", value=False)

    st.sidebar.markdown("---")
    st.sidebar.markdown("#### Thresholds")
    st.sidebar.code(f"KS alpha: {thresholds['ks_alpha']}", language=None)
    st.sidebar.code(
        f"PSI warn / alert: {thresholds['psi_warn']} / {thresholds['psi_alert']}",
        language=None,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("#### Tech Stack")
    tech_items = [
        ("SciPy KS test", "Continuous feature shift, p-value per batch."),
        ("Custom PSI", "Banking-style population stability from scratch."),
        ("Evidently AI", "Interactive HTML monitoring reports."),
        ("OpenRouter LLM", "Structured remediation plan with fallback."),
        ("MLflow", "One tracked experiment run per batch."),
        ("Streamlit + Plotly", "Interactive dashboard and charts."),
    ]
    for name, desc in tech_items:
        st.sidebar.markdown(
            f"""
<div class="dm-sidebar-card">
  <div class="dm-tech-name">{escape(name)}</div>
  <div class="dm-tech-desc">{escape(desc)}</div>
</div>
            """,
            unsafe_allow_html=True,
        )
    return int(batch_number), bool(auto_play)


def render_hero(drift_log: list[dict[str, Any]], selected: dict[str, Any]) -> None:
    """Render the hero and selected batch status panel.

    Args:
        drift_log: List of batch drift results.
        selected: Selected batch result.

    Returns:
        None.
    """
    status = classify_batch(selected)
    dot_class = "alert" if status == "alert" else "warn" if status == "warn" else ""
    drifted_count = len(selected["drifted_features"])
    pct = round((int(selected["batch_number"]) / N_BATCHES) * 100)
    status_text = "ALERT" if status == "alert" else "WARN" if status == "warn" else "STABLE"
    st.markdown(
        f"""
<div class="dm-shell">
  <div class="dm-hero">
    <div class="dm-title-card">
      <div class="dm-micro">// model monitoring command center</div>
      <h1 class="dm-title">Drift Intelligence</h1>
      <div class="dm-subtitle">
        Real production-style playback for 30 bank churn batches. KS tests,
        custom PSI, MLflow tracking, Evidently reports, and LLM remediation
        are consolidated into one operating surface.
      </div>
      <div class="dm-status-row">
        <span class="dm-pill"><span class="dm-dot {dot_class}"></span>{status_text}</span>
        <span class="dm-pill">Batch {int(selected["batch_number"]):03d} / 030</span>
        <span class="dm-pill">{len(drift_log)} batches analyzed</span>
        <span class="dm-pill">Drift injection begins at batch 10</span>
      </div>
    </div>
    <div class="dm-pulse-card">
      <div>
        <div class="dm-score">{drifted_count}</div>
        <div class="dm-score-label">drifted features in selected batch</div>
      </div>
      <div>
        <div class="dm-micro">playback progress</div>
        <div style="height:9px;background:#080a10;border:1px solid var(--dm-border);
                    border-radius:999px;overflow:hidden;margin-top:8px">
          <div style="height:100%;width:{pct}%;background:linear-gradient(90deg,
                      var(--dm-green),var(--dm-amber),var(--dm-red));
                      border-radius:999px"></div>
        </div>
      </div>
    </div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_kpis(drift_log: list[dict[str, Any]], selected: dict[str, Any]) -> None:
    """Render KPI cards.

    Args:
        drift_log: List of batch drift results.
        selected: Selected batch result.

    Returns:
        None.
    """
    kpis = compute_kpis(drift_log)
    kpis["Max KS"] = f"{max_ks(selected):.3f}"
    kpis["Max PSI"] = f"{max_psi(selected):.3f}"
    display_items = list(kpis.items())[:4]
    cards = []
    for label, value in display_items:
        cards.append(
            f"""
<div class="kpi">
  <div class="value">{escape(value)}</div>
  <div class="label">{escape(label)}</div>
</div>
            """
        )
    components.html(
        f"""
<style>
body {{
  margin: 0;
  background: transparent;
  font-family: "JetBrains Mono", monospace;
}}
.grid {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
}}
.kpi {{
  background: linear-gradient(180deg, rgba(28,33,46,.95), rgba(16,19,27,.95));
  border: 1px solid rgba(150,165,205,.22);
  border-radius: 8px;
  padding: 15px;
  min-height: 78px;
}}
.value {{
  color: #eef2ff;
  font-family: "Sora", sans-serif;
  font-size: 30px;
  font-weight: 700;
  line-height: 1.1;
}}
.label {{
  margin-top: 6px;
  color: #8e99b8;
  font-size: 10px;
  letter-spacing: .12em;
  text-transform: uppercase;
}}
</style>
<div class="grid">{''.join(cards)}</div>
        """,
        height=112,
        scrolling=False,
    )
    cols = st.columns(2)
    cols[0].metric("Selected batch max KS", f"{max_ks(selected):.3f}", "critical 0.136")
    cols[1].metric("Selected batch max PSI", f"{max_psi(selected):.3f}", "warn 0.10 / alert 0.20")


def heatmap_payload(drift_log: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build a compact heatmap payload for the embedded HTML component.

    Args:
        drift_log: List of batch drift results.

    Returns:
        List of heatmap cell dictionaries.
    """
    cells = []
    for result in drift_log:
        batch = int(result["batch_number"])
        for feature in FEATURE_COLS:
            if feature in result["ks_results"]:
                value = float(result["ks_results"][feature]["statistic"])
                drifted = bool(result["ks_results"][feature]["drifted"])
                status = "alert" if drifted else "ok"
                metric = "KS"
            else:
                psi_item = result["psi_results"][feature]
                value = float(psi_item["psi"])
                status = str(psi_item["status"])
                metric = "PSI"
            cells.append(
                {
                    "feature": feature,
                    "batch": batch,
                    "value": value,
                    "metric": metric,
                    "status": status,
                }
            )
    return cells


def render_heatmap(drift_log: list[dict[str, Any]]) -> None:
    """Render an interactive feature x batch drift heatmap.

    Args:
        drift_log: List of batch drift results.

    Returns:
        None.
    """
    payload = json.dumps(heatmap_payload(drift_log))
    features = json.dumps(FEATURE_COLS)
    html = f"""
<style>
body {{
  margin: 0;
  background: transparent;
  color: #eef2ff;
  font-family: "JetBrains Mono", monospace;
}}
.hm-wrap {{ padding: 0; }}
.hm-labels {{
  display: grid;
  grid-template-columns: 130px repeat(30, minmax(10px, 1fr));
  gap: 3px;
  margin-bottom: 7px;
}}
.hm-batch {{ color: #8e99b8; font-size: 10px; text-align: center; }}
.hm-row {{
  display: grid;
  grid-template-columns: 130px repeat(30, minmax(10px, 1fr));
  gap: 3px;
  align-items: center;
  margin-bottom: 3px;
}}
.hm-feature {{
  color: #8e99b8;
  font-size: 11px;
  text-align: right;
  padding-right: 9px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.hm-cell {{
  height: 25px;
  border-radius: 3px;
  cursor: pointer;
  border: 1px solid rgba(255,255,255,0.05);
  transition: transform .12s ease, opacity .12s ease;
}}
.hm-cell:hover {{ transform: scale(1.08); opacity: .88; }}
.hm-legend {{
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  margin-top: 13px;
  color: #8e99b8;
  font-size: 11px;
}}
.hm-swatch {{ width: 12px; height: 12px; border-radius: 2px; display:inline-block; }}
.hm-tip {{
  position: fixed;
  display: none;
  background: #10131b;
  border: 1px solid rgba(150,165,205,.32);
  border-radius: 8px;
  padding: 9px 12px;
  color: #eef2ff;
  font-size: 11px;
  line-height: 1.55;
  z-index: 10;
  box-shadow: 0 18px 50px rgba(0,0,0,.35);
}}
</style>
<div class="hm-wrap">
  <div class="hm-labels" id="labels"><div></div></div>
  <div id="rows"></div>
  <div class="hm-legend">
    <span><span class="hm-swatch" style="background:#1d9e75"></span> Stable</span>
    <span><span class="hm-swatch" style="background:#ba7517"></span> PSI warn</span>
    <span><span class="hm-swatch" style="background:#a32d2d"></span> Alert / KS drift</span>
    <span style="margin-left:auto">Drift zone begins at batch 10</span>
  </div>
</div>
<div class="hm-tip" id="tip"></div>
<script>
const cells = {payload};
const features = {features};
const labels = document.getElementById("labels");
for (let batch = 1; batch <= 30; batch++) {{
  const div = document.createElement("div");
  div.className = "hm-batch";
  div.textContent = [1,5,10,15,20,25,30].includes(batch) ? batch : "";
  labels.appendChild(div);
}}
const colorMap = {{ ok: "#1d9e75", warn: "#ba7517", alert: "#a32d2d" }};
const byFeature = new Map();
for (const cell of cells) {{
  if (!byFeature.has(cell.feature)) byFeature.set(cell.feature, []);
  byFeature.get(cell.feature).push(cell);
}}
const rows = document.getElementById("rows");
const tip = document.getElementById("tip");
for (const feature of features) {{
  const row = document.createElement("div");
  row.className = "hm-row";
  row.innerHTML = `<div class="hm-feature">${{feature}}</div>`;
  for (const cell of byFeature.get(feature)) {{
    const div = document.createElement("div");
    const alpha = Math.min(.95, .28 + Math.abs(cell.value) * 2.6);
    div.className = "hm-cell";
    div.style.background = colorMap[cell.status] || colorMap.ok;
    div.style.opacity = alpha;
    div.onmousemove = event => {{
      tip.style.display = "block";
      tip.style.left = (event.clientX + 14) + "px";
      tip.style.top = (event.clientY - 6) + "px";
      const batchLabel = String(cell.batch).padStart(3, "0");
      const metricValue = cell.value.toFixed(4);
      tip.innerHTML = `<strong>${{cell.feature}}</strong> / batch ${{batchLabel}}`
        + `<br>${{cell.metric}}: ${{metricValue}}`
        + `<br>Status: ${{cell.status.toUpperCase()}}`;
    }};
    div.onmouseleave = () => tip.style.display = "none";
    row.appendChild(div);
  }}
  rows.appendChild(row);
}}
</script>
    """
    components.html(html, height=440, scrolling=False)


def style_figure(fig: go.Figure, title: str) -> go.Figure:
    """Apply the shared Plotly theme.

    Args:
        fig: Plotly figure to style.
        title: Figure title.

    Returns:
        Styled Plotly figure.
    """
    fig.update_layout(
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(16,19,27,0.85)",
        font={"color": "#eef2ff", "family": "JetBrains Mono"},
        margin={"l": 38, "r": 24, "t": 58, "b": 35},
        legend={"orientation": "h", "y": -0.18},
    )
    fig.update_xaxes(gridcolor="rgba(150,165,205,0.12)")
    fig.update_yaxes(gridcolor="rgba(150,165,205,0.12)")
    return fig


def render_timeline(drift_log: list[dict[str, Any]]) -> None:
    """Render a drift trajectory timeline.

    Args:
        drift_log: List of batch drift results.

    Returns:
        None.
    """
    x_values = [item["batch_number"] for item in drift_log]
    y_values = [len(item["drifted_features"]) for item in drift_log]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=y_values,
            mode="lines+markers",
            line={"color": "#34d7e8", "width": 3},
            marker={"size": 7, "color": "#eef2ff", "line": {"color": "#34d7e8", "width": 2}},
            name="Drifted features",
        )
    )
    fig.add_vrect(
        x0=10,
        x1=N_BATCHES,
        fillcolor="#f2a93b",
        opacity=0.08,
        line_width=0,
        annotation_text="Drift injection zone",
    )
    drifted = [item for item in drift_log if item["drift_detected"]]
    if drifted:
        first_drift = int(drifted[0]["batch_number"])
        fig.add_vline(
            x=first_drift,
            line_color="#f05264",
            line_dash="dot",
            annotation_text="First detector alert",
        )
    st.plotly_chart(
        style_figure(fig, "// Drift trajectory"),
        use_container_width=True,
    )


def render_feature_evolution(drift_log: list[dict[str, Any]], thresholds: dict[str, float]) -> None:
    """Render KS and PSI feature evolution charts.

    Args:
        drift_log: List of batch drift results.
        thresholds: Detector thresholds.

    Returns:
        None.
    """
    x_values = [item["batch_number"] for item in drift_log]
    palette = px.colors.qualitative.Bold
    ks_fig = go.Figure()
    for index, feature in enumerate(KS_FEATURES):
        ks_fig.add_trace(
            go.Scatter(
                x=x_values,
                y=[item["ks_results"][feature]["statistic"] for item in drift_log],
                mode="lines",
                name=feature,
                line={"width": 2.4, "color": palette[index % len(palette)]},
            )
        )
    ks_fig.add_hline(
        y=KS_CRITICAL_VALUE,
        line_dash="dash",
        line_color="#f05264",
        annotation_text="KS critical 0.136",
    )

    psi_fig = go.Figure()
    for index, feature in enumerate(PSI_FEATURES):
        psi_fig.add_trace(
            go.Scatter(
                x=x_values,
                y=[item["psi_results"][feature]["psi"] for item in drift_log],
                mode="lines",
                name=feature,
                line={"width": 2.2, "color": palette[index % len(palette)]},
            )
        )
    psi_fig.add_hline(
        y=thresholds["psi_warn"],
        line_dash="dash",
        line_color="#f2a93b",
        annotation_text="PSI warn",
    )
    psi_fig.add_hline(
        y=thresholds["psi_alert"],
        line_dash="dash",
        line_color="#f05264",
        annotation_text="PSI alert",
    )

    left, right = st.columns(2)
    left.plotly_chart(style_figure(ks_fig, "// KS evolution"), use_container_width=True)
    right.plotly_chart(style_figure(psi_fig, "// PSI evolution"), use_container_width=True)


def render_feature_tags(selected: dict[str, Any]) -> None:
    """Render feature status tags for the selected batch.

    Args:
        selected: Selected batch result.

    Returns:
        None.
    """
    drifted = set(selected["drifted_features"])
    html = ['<div class="dm-feature-tags">']
    for feature in FEATURE_COLS:
        status = "alert" if feature in drifted else "ok"
        html.append(f'<span class="dm-tag {status}">{escape(feature)}</span>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def render_metric_tables(selected: dict[str, Any]) -> None:
    """Render KS and PSI metric tables.

    Args:
        selected: Selected batch result.

    Returns:
        None.
    """
    left, right = st.columns(2)
    with left:
        rows = [
            "<table class='dm-table'>",
            "<tr><th>Feature</th><th>KS stat</th><th>p-value</th><th>Status</th></tr>",
        ]
        for feature, item in selected["ks_results"].items():
            status = "DRIFT" if item["drifted"] else "OK"
            color = "var(--dm-red)" if item["drifted"] else "var(--dm-green)"
            rows.append(
                "<tr>"
                f"<td>{escape(feature)}</td><td>{item['statistic']:.4f}</td>"
                f"<td>{item['p_value']:.5f}</td><td style='color:{color}'>{status}</td>"
                "</tr>"
            )
        rows.append("</table>")
        st.markdown('<div class="dm-card">' + "".join(rows) + "</div>", unsafe_allow_html=True)
    with right:
        rows = [
            "<table class='dm-table'>",
            "<tr><th>Feature</th><th>PSI</th><th>Status</th></tr>",
        ]
        colors = {"ok": "var(--dm-green)", "warn": "var(--dm-amber)", "alert": "var(--dm-red)"}
        for feature, item in selected["psi_results"].items():
            status = str(item["status"])
            rows.append(
                "<tr>"
                f"<td>{escape(feature)}</td><td>{item['psi']:.4f}</td>"
                f"<td style='color:{colors[status]}'>{status.upper()}</td>"
                "</tr>"
            )
        rows.append("</table>")
        st.markdown('<div class="dm-card">' + "".join(rows) + "</div>", unsafe_allow_html=True)


def render_batch_bar(selected: dict[str, Any]) -> None:
    """Render a selected-batch KS bar chart.

    Args:
        selected: Selected batch result.

    Returns:
        None.
    """
    features = list(selected["ks_results"].keys())
    values = [selected["ks_results"][feature]["statistic"] for feature in features]
    colors = [
        "#f05264" if selected["ks_results"][feature]["drifted"] else "#4ba3ff"
        for feature in features
    ]
    fig = go.Figure(data=[go.Bar(x=features, y=values, marker_color=colors)])
    fig.add_hline(
        y=KS_CRITICAL_VALUE,
        line_dash="dash",
        line_color="#f05264",
        annotation_text="alpha 0.05 critical value",
    )
    st.plotly_chart(
        style_figure(fig, f"// Batch {int(selected['batch_number']):03d} KS profile"),
        use_container_width=True,
    )


def render_llm_plan() -> None:
    """Render the LLM remediation plan section.

    Returns:
        None.
    """
    payload = get_llm_payload()
    if payload is None:
        st.info("LLM plan pending. Run: python -m src.pipeline")
        return
    response = payload.get("llm_response", {})
    model = payload.get("model_used", "unknown model")
    severity = str(response.get("severity", "unknown")).upper()
    st.markdown(
        f"""
<div class="dm-card">
  <div class="dm-micro">// LLM remediation plan | powered by {escape(model)}</div>
  <div class="dm-status-row"><span class="dm-pill">{escape(severity)}</span></div>
</div>
        """,
        unsafe_allow_html=True,
    )
    for key in ["root_cause_hypothesis", "business_impact", "retraining_recommendation"]:
        value = str(response.get(key, "Not available."))
        st.markdown(
            f"""
<div class="dm-remediation">
  <div class="dm-micro">{escape(key)}</div>
  <div style="font-family:Sora,sans-serif;line-height:1.65;margin-top:6px">{escape(value)}</div>
</div>
            """,
            unsafe_allow_html=True,
        )
    actions = response.get("immediate_actions", [])
    if isinstance(actions, list) and actions:
        st.code("\n".join(f"{idx + 1}. {item}" for idx, item in enumerate(actions)))


def render_evidently_viewer() -> None:
    """Render an Evidently report selector and embedded report.

    Returns:
        None.
    """
    if not EVIDENTLY_DIR.exists():
        st.info("No Evidently reports found yet.")
        return
    reports = sorted(EVIDENTLY_DIR.glob("*.html"))
    if not reports:
        st.info("No Evidently reports found yet.")
        return
    selected = st.selectbox("Evidently HTML report", reports, format_func=lambda path: path.name)
    try:
        html = selected.read_text(encoding="utf-8")
    except OSError as exc:
        st.error(f"Unable to load report: {exc}")
        return
    components.html(html, height=TABLE_HEIGHT, scrolling=True)


def handle_autoplay(auto_play: bool, batch_number: int) -> None:
    """Advance the selected batch when auto-play is enabled.

    Args:
        auto_play: Whether auto-play is active.
        batch_number: Current selected batch number.

    Returns:
        None.
    """
    if not auto_play:
        return
    time.sleep(AUTO_PLAY_SECONDS)
    next_batch = 1 if batch_number >= N_BATCHES else batch_number + 1
    st.session_state["current_batch"] = next_batch
    st.rerun()


def main() -> None:
    """Render the full dashboard.

    Returns:
        None.
    """
    apply_theme()
    thresholds = get_thresholds()
    batch_number, auto_play = render_sidebar(thresholds)
    drift_log = get_drift_log()

    if not drift_log:
        st.warning("Run pipeline first: python -m src.pipeline")
        return

    selected = get_batch_result(drift_log, batch_number)
    render_hero(drift_log, selected)
    render_kpis(drift_log, selected)

    st.markdown('<div class="dm-section">// animated playback and feature status</div>', unsafe_allow_html=True)
    render_feature_tags(selected)
    render_timeline(drift_log)

    st.markdown(
        '<div class="dm-section">// drift heatmap | 11 features x 30 batches</div>',
        unsafe_allow_html=True,
    )
    render_heatmap(drift_log)

    st.markdown('<div class="dm-section">// selected batch inspector</div>', unsafe_allow_html=True)
    render_metric_tables(selected)
    render_batch_bar(selected)

    st.markdown('<div class="dm-section">// feature evolution</div>', unsafe_allow_html=True)
    render_feature_evolution(drift_log, thresholds)

    st.markdown('<div class="dm-section">// remediation and reports</div>', unsafe_allow_html=True)
    left, right = st.columns([0.9, 1.1])
    with left:
        render_llm_plan()
    with right:
        render_evidently_viewer()

    handle_autoplay(auto_play, batch_number)


if __name__ == "__main__":
    main()
