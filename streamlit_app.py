# -*- coding: utf-8 -*-
"""
MM-SET-WASSA: Multimodal Bearing Fault Diagnosis & Knowledge-Grounded QA Web Application.
Single-viewport academic English dashboard engineered for publication-grade inspection
and interactive vibration file diagnosis (.npy / .npz / .csv / .txt / .mat).
"""

from __future__ import annotations

import html
import importlib
from pathlib import Path
import re
import tempfile
from typing import Any

import matplotlib.pyplot as plt
import streamlit as st

import mm_set_wassa_core as mm
import inference_utils as iu
from model_hub import get_checkpoint_path

CORE_REQ_VERSION = "2.4.0-en-0p1s"
UTILS_REQ_VERSION = "2.4.0-en-0p1s"
UI_VERSION = "2.4.0-en-0p1s"
if getattr(mm, "CORE_VERSION", None) != CORE_REQ_VERSION:
    mm = importlib.reload(mm)
if getattr(iu, "UTILS_VERSION", None) != UTILS_REQ_VERSION:
    iu = importlib.reload(iu)
load_vibration_file = iu.load_vibration_file
render_live_signal_analysis_figure = iu.render_live_signal_analysis_figure


BASE_DIR = Path(__file__).resolve().parent
KB_DIR = BASE_DIR / "knowledge_base"
EXAMPLE_DIR = BASE_DIR / "examples"

DEFAULT_EN_QUESTION = "Identify the bearing health state and summarize key physical evidence."

DATASET_META = {
    "CWRU": {
        "label": "CWRU — SKF 6205 Bearing (4-Class: Healthy / Inner / Outer / Ball)",
        "example": EXAMPLE_DIR / "CWRU_inner_fault.npy",
        "example_name": "CWRU Inner Race Fault (CWRU_inner_fault.npy, 0.1 s)",
        "default_fs": 12000,
        "default_rpm": 1750,
    },
    "HUB": {
        "label": "HUB — Tri-Axial Multi-Severity (9-Class: Healthy + 0.5x/1.0x Faults)",
        "example": EXAMPLE_DIR / "HUB_severe_inner_fault.npy",
        "example_name": "HUB Severe Inner Race (HUB_severe_inner_fault.npy, 0.1 s)",
        "default_fs": 12000,
        "default_rpm": 1500,
    },
    "SDUST": {
        "label": "SDUST — SKF 6205 Crack-Size (10-Class: NC + 0.2/0.4/0.6 mm)",
        "example": EXAMPLE_DIR / "SDUST_inner_fault_0p4mm.npy",
        "example_name": "SDUST Inner Fault 0.4 mm (SDUST_inner_fault_0p4mm.npy, 0.1 s)",
        "default_fs": 12000,
        "default_rpm": 1500,
    },
    "Simulation": {
        "label": "Simulation — Calibrated Bearing (4-Class: Healthy / Inner / Outer / Ball)",
        "example": EXAMPLE_DIR / "Simulation_outer_fault.npy",
        "example_name": "Simulation Outer Race (Simulation_outer_fault.npy, 0.1 s)",
        "default_fs": 12000,
        "default_rpm": 1800,
    },
}


CUSTOM_CSS = """
<style>
  header[data-testid="stHeader"] {
      background: transparent !important;
      height: 2.3rem !important;
  }
  [data-testid="stAppDeployButton"] {
      display: none !important;
  }
  [data-testid="StyledFullScreenButton"],
  button[title="View fullscreen"],
  [data-testid="stElementToolbar"] {
      display: none !important;
  }
  .block-container {
      padding-top: 2.55rem !important;
      padding-bottom: 0.70rem !important;
      padding-left: 1.55rem !important;
      padding-right: 1.55rem !important;
      max-width: 100% !important;
  }
  div[data-testid="stVerticalBlock"] {
      gap: 0.62rem !important;
  }
  div[data-testid="stMarkdownContainer"],
  div[data-testid="stMarkdownContainer"] > p {
      margin-bottom: 0 !important;
  }
  section[data-testid="stSidebar"] .block-container {
      padding-top: 1.05rem !important;
      padding-bottom: 0.7rem !important;
      padding-left: 1.0rem !important;
      padding-right: 1.0rem !important;
  }
  section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {
      gap: 0.48rem !important;
  }
  section[data-testid="stSidebar"] hr {
      margin: 0.50rem 0 !important;
  }
  .mm-header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: nowrap;
      gap: 0.8rem;
      border-bottom: 2px solid #CBD5E1;
      padding-bottom: 0.36rem;
      margin-bottom: 0.16rem;
  }
  .mm-title {
      font-size: clamp(1.24rem, 1.02rem + 0.32vw, 1.62rem);
      font-weight: 750;
      color: #0F172A;
      letter-spacing: -0.01em;
      white-space: nowrap;
  }
  .mm-sub {
      font-size: clamp(0.80rem, 0.70rem + 0.16vw, 0.98rem);
      color: #475569;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
  }
  .mm-kpi-grid {
      display: grid;
      grid-template-columns: 1.12fr 0.85fr 1.03fr 1.50fr;
      gap: 0.68rem;
      margin-bottom: 0.18rem;
  }
  .mm-kpi-card {
      background: #F8FAFC;
      border: 1px solid #CBD5E1;
      border-radius: 8px;
      padding: 0.62rem 0.88rem;
      display: flex;
      flex-direction: column;
      justify-content: center;
  }
  .mm-kpi-card.state-fault {
      background: #FEF2F2;
      border-color: #FECACA;
  }
  .mm-kpi-card.state-healthy {
      background: #F0FDF4;
      border-color: #BBF7D0;
  }
  .mm-kpi-lbl {
      font-size: clamp(0.72rem, 0.64rem + 0.12vw, 0.86rem);
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: #64748B;
      margin-bottom: 0.14rem;
  }
  .mm-kpi-val {
      font-size: clamp(1.26rem, 1.04rem + 0.34vw, 1.68rem);
      font-weight: 750;
      color: #0F172A;
      line-height: 1.18;
  }
  .mm-kpi-card.state-fault .mm-kpi-val { color: #B91C1C; }
  .mm-kpi-card.state-healthy .mm-kpi-val { color: #15803D; }
  .mm-kpi-meta {
      font-size: clamp(0.78rem, 0.69rem + 0.14vw, 0.94rem);
      color: #475569;
      margin-top: 0.16rem;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
  }
  .mm-prob-row {
      display: grid;
      grid-template-columns: 1fr 58px;
      align-items: center;
      gap: 0.45rem;
      margin-bottom: 0.22rem;
  }
  .mm-prob-row:last-child { margin-bottom: 0; }
  .mm-prob-txt {
      font-size: clamp(0.78rem, 0.69rem + 0.14vw, 0.94rem);
      color: #1E293B;
      line-height: 1.22;
      margin-bottom: 2px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
  }
  .mm-prob-track {
      width: 100%;
      height: 7px;
      background: #E2E8F0;
      border-radius: 99px;
      overflow: hidden;
  }
  .mm-prob-fill {
      height: 100%;
      border-radius: 99px;
  }
  .mm-prob-fill.rank1 { background: #1D4ED8; }
  .mm-prob-fill.rank2 { background: #64748B; }
  .mm-prob-fill.rank3 { background: #94A3B8; }
  .mm-prob-pct {
      font-size: clamp(0.79rem, 0.70rem + 0.14vw, 0.95rem);
      font-weight: 700;
      color: #0F172A;
      text-align: right;
      font-variant-numeric: tabular-nums;
  }
  .mm-card {
      background: #FFFFFF;
      border: 1px solid #CBD5E1;
      border-radius: 8px;
      padding: 0.72rem 0.94rem;
      font-size: clamp(0.84rem, 0.74rem + 0.16vw, 1.00rem);
      line-height: 1.48;
      color: #1E293B;
  }
  .mm-card-title {
      font-size: clamp(0.92rem, 0.80rem + 0.18vw, 1.10rem);
      font-weight: 750;
      color: #0F172A;
      border-bottom: 1.4px solid #E2E8F0;
      padding-bottom: 0.30rem;
      margin-bottom: 0.44rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.5rem;
  }
  .mm-badge {
      font-size: clamp(0.73rem, 0.65rem + 0.12vw, 0.86rem);
      font-weight: 600;
      background: #EFF6FF;
      color: #1D4ED8;
      border: 1px solid #BFDBFE;
      border-radius: 99px;
      padding: 0.10rem 0.58rem;
      white-space: nowrap;
  }
  .mm-ev-grid {
      display: grid;
      grid-template-columns: 1.42fr 0.78fr;
      gap: 0.72rem;
      align-items: start;
  }
  .mm-kv-list {
      margin: 0;
      padding-left: 1.10rem;
  }
  .mm-kv-list li {
      margin-bottom: 0.22rem;
  }
  .mm-kv-list li:last-child {
      margin-bottom: 0;
  }
  .mm-kv-list code {
      font-size: clamp(0.78rem, 0.70rem + 0.14vw, 0.92rem);
      background: #F1F5F9;
      padding: 0.04rem 0.30rem;
      border-radius: 4px;
      color: #0F172A;
  }
  .mm-kin-tbl {
      width: 100%;
      border-collapse: collapse;
      font-size: clamp(0.79rem, 0.71rem + 0.14vw, 0.94rem);
      margin-top: 0.24rem;
  }
  .mm-kin-tbl th {
      background: #F1F5F9;
      color: #334155;
      font-weight: 700;
      padding: 0.24rem 0.38rem;
      border-top: 1.5px solid #475569;
      border-bottom: 1px solid #94A3B8;
      text-align: center;
  }
  .mm-kin-tbl td {
      padding: 0.22rem 0.38rem;
      border-bottom: 1px solid #E2E8F0;
      text-align: center;
      font-variant-numeric: tabular-nums;
  }
  .mm-kin-tbl tr:last-child td {
      border-bottom: 1.5px solid #475569;
  }
  .mm-kb-sec {
      margin-bottom: 0.48rem;
  }
  .mm-kb-sec:last-child {
      margin-bottom: 0;
  }
  .mm-kb-h {
      font-size: clamp(0.84rem, 0.75rem + 0.15vw, 0.98rem);
      font-weight: 750;
      color: #1E3A8A;
      margin-bottom: 0.16rem;
  }
  .mm-lit-item {
      background: #F8FAFC;
      border-left: 3px solid #2563EB;
      padding: 0.32rem 0.56rem;
      margin-bottom: 0.30rem;
      border-radius: 0 5px 5px 0;
      font-size: clamp(0.81rem, 0.72rem + 0.14vw, 0.95rem);
      line-height: 1.42;
  }
  .mm-lit-item:last-child {
      margin-bottom: 0;
  }
  .mm-lit-src {
      color: #475569;
      font-style: italic;
      font-size: clamp(0.74rem, 0.67rem + 0.11vw, 0.86rem);
      margin-top: 0.08rem;
  }
  .mm-qa-history {
      background: #F8FAFC;
      border: 1px solid #CBD5E1;
      border-radius: 8px;
      padding: 0.68rem 0.92rem;
      min-height: clamp(220px, 28vh, 420px);
      max-height: clamp(270px, 35vh, 520px);
      overflow-y: auto;
      scrollbar-width: thin;
      font-size: clamp(0.85rem, 0.75rem + 0.16vw, 1.00rem);
      line-height: 1.52;
      color: #0F172A;
  }
  .mm-qa-turn {
      padding: 0.42rem 0;
      border-bottom: 1px dashed #CBD5E1;
  }
  .mm-qa-turn:first-child {
      padding-top: 0;
  }
  .mm-qa-turn:last-child {
      padding-bottom: 0;
      border-bottom: none;
  }
  .mm-qa-turn-tag {
      display: inline-block;
      font-size: clamp(0.72rem, 0.65rem + 0.11vw, 0.84rem);
      font-weight: 700;
      color: #1D4ED8;
      background: #EFF6FF;
      border: 1px solid #BFDBFE;
      border-radius: 4px;
      padding: 0.03rem 0.40rem;
      margin-right: 0.40rem;
      vertical-align: 1px;
  }
  .mm-qa-history code {
      font-size: clamp(0.80rem, 0.72rem + 0.14vw, 0.94rem);
      background: #E2E8F0;
      padding: 0.04rem 0.30rem;
      border-radius: 4px;
  }
  .mm-qa-q {
      font-size: clamp(0.83rem, 0.74rem + 0.15vw, 0.97rem);
      color: #334155;
      margin-bottom: 0.16rem;
  }
  .mm-qa-hdr {
      font-size: clamp(0.92rem, 0.80rem + 0.18vw, 1.10rem);
      font-weight: 750;
      color: #0F172A;
      margin-top: 0.10rem;
      margin-bottom: 0.04rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
  }
  .mm-qa-meta {
      font-size: clamp(0.76rem, 0.68rem + 0.12vw, 0.90rem);
      font-weight: 500;
      color: #64748B;
  }
  div[data-testid="stButton"] > button,
  div[data-testid="stFormSubmitButton"] > button {
      padding-top: 0.36rem !important;
      padding-bottom: 0.36rem !important;
      font-size: clamp(0.84rem, 0.75rem + 0.14vw, 0.98rem) !important;
      min-height: 2.45rem !important;
  }
  div[data-testid="stForm"] {
      border: none !important;
      padding: 0 !important;
  }
  div[data-testid="stTextInput"] input {
      padding-top: 0.42rem !important;
      padding-bottom: 0.42rem !important;
      font-size: clamp(0.84rem, 0.75rem + 0.14vw, 0.98rem) !important;
      min-height: 2.45rem !important;
  }
</style>
"""


@st.cache_resource(max_entries=2, show_spinner="Loading MM-SET-WASSA checkpoint and bearing knowledge base...")
def load_engine(dataset_name: str, cache_ver: str = CORE_REQ_VERSION) -> mm.MMSetWASSADiagnosticEngine:
    _ = cache_ver
    ckpt_path = get_checkpoint_path(dataset_name)
    cfg = dict(mm.CONFIG)
    cfg["KB_DIR"] = str(KB_DIR)
    return mm.MMSetWASSADiagnosticEngine(ckpt_path, dataset_name, kb_dir=KB_DIR, cfg=cfg, device="auto")


def execute_diagnosis(
    file_path: Path,
    display_name: str,
    dataset_name: str,
    fs: int,
    rpm: float | None,
    question: str,
) -> dict[str, Any]:
    wave_arr, valid_ch, load_note = load_vibration_file(file_path, dataset_hint=dataset_name)
    engine = load_engine(dataset_name)
    record = engine.diagnose_waveform(
        wave_arr,
        fs=fs,
        valid_channels=valid_ch,
        sample_name=f"{dataset_name}/{display_name}",
        question=question or DEFAULT_EN_QUESTION,
        rpm=rpm,
        top_k_lit=2,
    )
    return {
        "record": record,
        "load_note": load_note,
        "wave_arr": wave_arr,
        "valid_ch": valid_ch,
        "fs": fs,
        "display_name": display_name,
        "dataset": dataset_name,
    }


def _e(val: Any) -> str:
    return html.escape(str(val))


def _md_inline_to_html(text: str) -> str:
    s = html.escape(str(text))
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    return s


def _trim(text: str, max_chars: int) -> str:
    s = " ".join(str(text).split())
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") + "..."


def render_kpi_strip_html(res: dict[str, Any]) -> str:
    rec = res["record"]
    ev = rec["evidence"]
    kb = rec["knowledge"]
    gen = rec["decoder_generated"]
    is_healthy = (kb.get("family_key") == "healthy")
    state_cls = "state-healthy" if is_healthy else "state-fault"
    sev_txt = f" · {kb['severity']}" if kb.get("severity") else ""
    code_txt = rec.get("pred_code", rec["pred_en"])
    nll_val = -float(gen.get("mean_logprob", 0.0))

    bars = []
    for idx, item in enumerate(rec["top_probs"], 1):
        pct = max(0.0, min(100.0, float(item["prob_pct"])))
        bars.append(
            f'<div class="mm-prob-row">'
            f'  <div>'
            f'    <div class="mm-prob-txt"><strong>{_e(item["en_name"])}</strong> ({_e(item.get("code", ""))})</div>'
            f'    <div class="mm-prob-track"><div class="mm-prob-fill rank{idx}" style="width:{pct:.1f}%"></div></div>'
            f'  </div>'
            f'  <div class="mm-prob-pct">{pct:.2f}%</div>'
            f'</div>'
        )

    return f"""
    <div class="mm-kpi-grid">
      <div class="mm-kpi-card {state_cls}">
        <div class="mm-kpi-lbl">Predicted Health State</div>
        <div class="mm-kpi-val">{_e(rec['pred_en'])}</div>
        <div class="mm-kpi-meta">Model: {_e(res['dataset'])} · Code: {_e(code_txt)}{_e(sev_txt)}</div>
      </div>
      <div class="mm-kpi-card">
        <div class="mm-kpi-lbl">Fusion Confidence</div>
        <div class="mm-kpi-val">{rec['confidence_pct']:.2f}%</div>
        <div class="mm-kpi-meta">Causal NLL={nll_val:.3f} · Multi-RBF</div>
      </div>
      <div class="mm-kpi-card">
        <div class="mm-kpi-lbl">Dominant Spectral Peaks</div>
        <div class="mm-kpi-val">SET {ev['set_log_peak_hz']:.0f} Hz</div>
        <div class="mm-kpi-meta">FFT {ev['fft_peak_hz']:.0f} Hz · {ev['n_active_channels']} ch @ {ev['eff_fs']:,} Hz</div>
      </div>
      <div class="mm-kpi-card">
        <div class="mm-kpi-lbl">Top-3 Calibrated Posterior Probabilities</div>
        {"".join(bars)}
      </div>
    </div>
    """


def render_evidence_kinematics_html(res: dict[str, Any]) -> str:
    rec = res["record"]
    ev = rec["evidence"]
    kb = rec["knowledge"]
    gen = rec["decoder_generated"]

    kin_html = '<div style="font-size:0.78rem;color:#64748B;">Bearing geometry not configured.</div>'
    if kb.get("kinematics"):
        kin = kb["kinematics"]
        orders = kin["orders"]
        freqs = kin.get("freqs_hz") or {}
        rpm_hdr = f"{kin['rpm']:.0f} RPM (f_r={freqs['f_r']} Hz)" if freqs else "Orders Only"
        rows_html = []
        for k in ("BPFO", "BPFI", "BSF", "FTF"):
            hz_str = f"{freqs[k]:.1f}" if k in freqs else "—"
            rows_html.append(f"<tr><td><strong>{k}</strong></td><td>{orders[k]:.3f}×</td><td>{hz_str}</td></tr>")
        kin_html = (
            f'<div style="font-size:0.79rem;font-weight:700;color:#1E3A8A;">Kinematics @ {_e(rpm_hdr)}</div>'
            f'<table class="mm-kin-tbl">'
            f'<thead><tr><th>Mode</th><th>Order</th><th>Hz</th></tr></thead>'
            f'<tbody>{"".join(rows_html)}</tbody></table>'
        )

    rms_str = ", ".join(f"{x:.3f}" for x in ev["ch_rms"])
    kurt_str = ", ".join(f"{x:.2f}" for x in ev["ch_kurtosis"])
    crest_str = ", ".join(f"{x:.2f}" for x in ev["ch_crest_factor"])

    return f"""
    <div class="mm-card" style="margin-top:0.10rem;">
      <div class="mm-card-title">
        <span>Quantitative Physical Evidence &amp; Bearing Kinematics</span>
        <span class="mm-badge">{_e(res['display_name'])} · {_e(res['load_note'])}</span>
      </div>
      <div class="mm-ev-grid">
        <ul class="mm-kv-list">
          <li><strong>Causal Decoder:</strong> <code>{_e(gen.get('en_summary', ''))}</code></li>
          <li><strong>Obs Token:</strong> <code>{_e(ev['obs_cue'])}</code></li>
          <li><strong>Hilbert Env / FFT:</strong> <code>{ev['env_min']}–{ev['env_max']}</code> · Peak <code>{ev['fft_peak_hz']} Hz</code></li>
          <li><strong>SET TFR Ridges:</strong> Log <code>{ev['set_log_peak_hz']} Hz</code> · Band <code>{ev['set_lin_band_hz'][0]}–{ev['set_lin_band_hz'][1]} Hz</code></li>
          <li><strong>Impulsiveness:</strong> RMS <code>[{rms_str}]</code> · Kurt <code>[{kurt_str}]</code> · Crest <code>[{crest_str}]</code></li>
        </ul>
        <div>{kin_html}</div>
      </div>
    </div>
    """


def render_knowledge_panel_html(res: dict[str, Any]) -> str:
    rec = res["record"]
    kb = rec["knowledge"]
    sev_badge = f"{kb['family_en']} ({kb['severity']})" if kb.get("severity") else kb["family_en"]

    rules_li = []
    for r in kb.get("rules", [])[:2]:
        rules_li.append(
            f"<li><strong>[{_e(r['id'])}] {_e(r['title'])}</strong> "
            f"(<code>{_e(r['kinematic_formula'])}</code>): {_e(r['description'])}</li>"
        )
    rules_block = f'<ul class="mm-kv-list" style="margin-top:0.18rem;">{"".join(rules_li)}</ul>' if rules_li else ""

    lit_blocks = []
    for lit in kb.get("literature", [])[:2]:
        lit_blocks.append(
            f'<div class="mm-lit-item">'
            f'  <strong>[{_e(lit["id"])}]</strong> {_e(lit["statement"])}'
            f'  <div class="mm-lit-src">{_e(lit["source_title"])} ({_e(lit["year"])}, {_e(lit["locator"])})</div>'
            f'</div>'
        )
    lit_html = "".join(lit_blocks) if lit_blocks else '<div style="color:#64748B;">No literature entries retrieved.</div>'

    return f"""
    <div class="mm-card">
      <div class="mm-card-title">
        <span>Knowledge-Grounded Mechanism, Literature &amp; Action</span>
        <span class="mm-badge">{_e(sev_badge)}</span>
      </div>
      <div class="mm-kb-sec">
        <div class="mm-kb-h">1. Fault Mechanism &amp; Engineering Rules</div>
        <div>{_e(kb.get('mechanism', ''))}</div>
        {rules_block}
      </div>
      <div class="mm-kb-sec">
        <div class="mm-kb-h">2. Peer-Reviewed Literature Support (Offline SQLite KB)</div>
        {lit_html}
      </div>
      <div class="mm-kb-sec">
        <div class="mm-kb-h">3. Field Verification &amp; Maintenance Action</div>
        <ul class="mm-kv-list">
          <li><strong>Verify:</strong> {_e(kb.get('verification', ''))}</li>
          <li><strong>Action:</strong> {_e(kb.get('maintenance', ''))}</li>
        </ul>
      </div>
    </div>
    """


def _store_diagnosis(res: dict[str, Any]):
    if st.session_state.diag_result is not None:
        st.session_state.prev_record = st.session_state.diag_result["record"]
    st.session_state.diag_result = res
    rec = res["record"]
    ev = rec["evidence"]
    st.session_state.qa_history = [
        {
            "tag": "Summary",
            "q": "Initial Diagnosis Summary",
            "a": (
                f"Diagnosed `{res['display_name']}` ({res['dataset']}): **{rec['pred_en']}** "
                f"(confidence **{rec['confidence_pct']:.2f}%**, SET log peak **{ev['set_log_peak_hz']} Hz**, "
                f"FFT peak **{ev['fft_peak_hz']} Hz**). Click any quick-query button above or ask multiple follow-up questions below."
            ),
        }
    ]


def render_qa_history_html(history: list[dict[str, str]]) -> str:
    blocks = []
    # Display latest turn first so new answers appear immediately while keeping all earlier turns preserved below
    for item in reversed(history):
        tag_html = f'<span class="mm-qa-turn-tag">{_e(item.get("tag", "QA"))}</span>'
        q_html = f'<div class="mm-qa-q">{tag_html}<strong>Q:</strong> {_e(item["q"])}</div>'
        a_html = f'<div><strong>A:</strong> {_md_inline_to_html(item["a"])}</div>'
        blocks.append(f'<div class="mm-qa-turn">{q_html}{a_html}</div>')
    return f'<div class="mm-qa-history">{"".join(blocks)}</div>'


def main():
    st.set_page_config(
        page_title="MM-SET-WASSA Bearing Fault Diagnosis & Knowledge QA",
        page_icon="⚙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if st.session_state.get("ui_version") != UI_VERSION:
        st.session_state.ui_version = UI_VERSION
        st.session_state.diag_result = None
        st.session_state.prev_record = None
        st.session_state.qa_history = []

    if "diag_result" not in st.session_state:
        st.session_state.diag_result = None
    if "prev_record" not in st.session_state:
        st.session_state.prev_record = None
    if "qa_history" not in st.session_state:
        st.session_state.qa_history = []

    with st.sidebar:
        st.markdown("### 1. Model & Signal Input")
        ds_keys = list(DATASET_META.keys())
        dataset_name = st.selectbox(
            "Pretrained MM-SET-WASSA Model",
            options=ds_keys,
            index=0,
            format_func=lambda k: DATASET_META[k]["label"],
        )
        meta = DATASET_META[dataset_name]

        input_mode = st.radio(
            "Input Source",
            options=["Built-in Example (1-Click Demo)", "Upload Vibration File"],
            index=0,
        )

        uploaded_file = None
        if input_mode == "Upload Vibration File":
            uploaded_file = st.file_uploader(
                "Upload Vibration Signal",
                type=["npy", "npz", "csv", "txt", "mat"],
                help="Supports 1D/multi-channel .npy/.npz, delimited .csv/.txt, and CWRU/generic .mat files.",
            )
        else:
            st.caption(f"Selected: **{meta['example_name']}**")

        fs_val = int(
            st.number_input("Sampling Rate Fs (Hz)", min_value=256, max_value=200000, value=meta["default_fs"], step=100)
        )
        use_rpm = st.checkbox("Compute Theoretical Kinematics (RPM)", value=True)
        rpm_val = (
            float(st.number_input("Shaft Speed (RPM)", min_value=1, max_value=30000, value=int(meta["default_rpm"]), step=50))
            if use_rpm
            else None
        )

        question_in = st.text_input("Diagnostic Prompt", value=DEFAULT_EN_QUESTION)
        run_clicked = st.button("🔍 Run Diagnosis & KB Retrieval", type="primary", width="stretch")

        st.divider()
        st.markdown(
            "**5-Fold Leak-Free Accuracy (0.1 s)**  \n"
            "CWRU: `96.43%` · HUB: `94.86%`  \n"
            "SDUST: `93.72%` · Sim: `97.33%`"
        )
        st.caption("Tip: Collapse sidebar («) for wide paper screenshots.")

    # Auto-load built-in CWRU demonstration on initial open
    if st.session_state.diag_result is None and not run_clicked:
        ex_path = meta["example"]
        if ex_path.is_file():
            with st.spinner(f"Initializing MM-SET-WASSA demo ({ex_path.name})..."):
                res = execute_diagnosis(ex_path, ex_path.name, dataset_name, fs_val, rpm_val, question_in)
                _store_diagnosis(res)

    if run_clicked:
        if input_mode == "Upload Vibration File":
            if uploaded_file is None:
                st.warning("Please upload a vibration signal file in the sidebar (or switch to Built-in Example).")
            else:
                with st.spinner("Running SET time-frequency extraction, multimodal inference, and KB retrieval..."):
                    suffix = Path(uploaded_file.name).suffix or ".npy"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                        tf.write(uploaded_file.getbuffer())
                        tmp_path = Path(tf.name)
                    try:
                        res = execute_diagnosis(tmp_path, uploaded_file.name, dataset_name, fs_val, rpm_val, question_in)
                    finally:
                        tmp_path.unlink(missing_ok=True)
                    _store_diagnosis(res)
        else:
            ex_path = meta["example"]
            with st.spinner(f"Running MM-SET-WASSA on {ex_path.name}..."):
                res = execute_diagnosis(ex_path, ex_path.name, dataset_name, fs_val, rpm_val, question_in)
                _store_diagnosis(res)

    # Compact Header
    st.markdown(
        """
        <div class="mm-header">
          <div class="mm-title">⚙️ MM-SET-WASSA: Multimodal Bearing Fault Diagnosis &amp; Knowledge-Grounded QA</div>
          <div class="mm-sub">0.1 s Window · 5-View SET · Causal Decoder · Multi-RBF · Offline KB</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    res = st.session_state.diag_result
    if res is None:
        st.info("Select a built-in example or upload a vibration file in the sidebar and click Run Diagnosis.")
        return

    rec = res["record"]

    # Row 1: Single-line KPI + Top-3 Probability Strip
    st.markdown(render_kpi_strip_html(res), unsafe_allow_html=True)

    # Row 2: Side-by-Side 2-Column Main Output Canvas (Zero Overflow)
    left_col, right_col = st.columns([1.14, 0.86], gap="small")
    with left_col:
        fig = render_live_signal_analysis_figure(
            res["wave_arr"],
            res["valid_ch"],
            res["fs"],
            mm,
            title_prefix=f"{res['display_name']}  |  Diagnosis: {rec['pred_en']} ({rec['confidence_pct']:.2f}%)",
            window_seconds=float(mm.CONFIG["WINDOW_SECONDS"]),
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.markdown(render_evidence_kinematics_html(res), unsafe_allow_html=True)

    with right_col:
        st.markdown(render_knowledge_panel_html(res), unsafe_allow_html=True)

    # Row 3: Compact Inline Interactive Knowledge-Base Follow-up QA (Multi-Turn History Preserved)
    n_user_turns = sum(1 for item in st.session_state.qa_history if item.get("tag") != "Summary")
    qa_meta_txt = (
        f"{n_user_turns} follow-up turn(s) saved · newest on top (scroll box for earlier turns)"
        if n_user_turns > 0
        else "Multi-turn history preserved inside the scrollable box below"
    )
    st.markdown(
        f'<div class="mm-qa-hdr"><span>💬 Interactive Knowledge-Base Follow-up QA</span>'
        f'<span class="mm-qa-meta">{_e(qa_meta_txt)}</span></div>',
        unsafe_allow_html=True,
    )
    q_cols = st.columns(4, gap="small")
    quick_q = None
    if q_cols[0].button("📌 Physical Evidence", width="stretch"):
        quick_q = "What are the quantitative spectral peaks and physical evidence supporting this diagnosis?"
    if q_cols[1].button("📚 Mechanism & Literature", width="stretch"):
        quick_q = "Explain the bearing fault mechanism and cite supporting peer-reviewed literature."
    if q_cols[2].button("🛠️ Maintenance & Scope", width="stretch"):
        quick_q = "What field verification, maintenance actions, and diagnostic caveats apply?"
    if q_cols[3].button("⚖️ Compare Previous", width="stretch"):
        quick_q = "Compare this diagnosis with the previous vibration record."

    with st.form("qa_inline_form", clear_on_submit=True, border=False):
        in_col, btn_col, clr_col = st.columns([5.2, 0.9, 0.7], gap="small")
        with in_col:
            typed_q = st.text_input(
                "Follow-up question",
                placeholder="Ask a follow-up question (e.g., Explain BPFI sidebands, spectral peaks, or maintenance action)...",
                label_visibility="collapsed",
            )
        with btn_col:
            submitted = st.form_submit_button("Ask KB", width="stretch")
        with clr_col:
            cleared = st.form_submit_button("Clear", width="stretch")

    if cleared:
        st.session_state.qa_history = [item for item in st.session_state.qa_history if item.get("tag") == "Summary"]
        st.rerun()

    active_q = quick_q or (typed_q.strip() if submitted and typed_q.strip() else None)
    if active_q:
        engine = load_engine(res["dataset"])
        ans = engine.answer_followup(rec, active_q, prev_record=st.session_state.prev_record)
        turn_no = sum(1 for item in st.session_state.qa_history if item.get("tag") != "Summary") + 1
        st.session_state.qa_history.append({"tag": f"Turn #{turn_no}", "q": active_q, "a": ans})
        st.rerun()

    if st.session_state.qa_history:
        st.markdown(render_qa_history_html(st.session_state.qa_history), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
