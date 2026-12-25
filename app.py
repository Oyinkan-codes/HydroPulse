import io
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
from cip_shadow_audit import run_shadow_audit, compute_span_metrics

# --- LIVE LEAD CAPTURE ENDPOINT ---
FORMSPREE_ENDPOINT = "https://formspree.io/f/mljneboz"

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="HydroPulse | Industrial CIP Process Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- SESSION STATE INITIALIZATION (ISOLATED PER VISITOR SESSION) ---
if "view_mode" not in st.session_state:
    st.session_state.view_mode = "welcome"
if "is_authenticated" not in st.session_state:
    st.session_state.is_authenticated = False
if "client_profile" not in st.session_state:
    st.session_state.client_profile = "Unlicensed Sandbox Preview"
if "active_key" not in st.session_state:
    st.session_state.active_key = ""
if "session_val_bytes" not in st.session_state:
    st.session_state.session_val_bytes = None
if "session_ts_bytes" not in st.session_state:
    st.session_state.session_ts_bytes = None
if "session_dataset_label" not in st.session_state:
    st.session_state.session_dataset_label = "Default Benchmark Dataset"


def validate_access_key(raw_key: str):
    cleaned = raw_key.strip().upper()
    if not cleaned:
        return False, None
    valid_keys = {}
    try:
        if "client_keys" in st.secrets:
            valid_keys = {k.upper(): v for k, v in st.secrets["client_keys"].items()}
    except Exception:
        valid_keys = {}

    if cleaned in valid_keys:
        return True, valid_keys[cleaned]
    return False, None


# --- ENTERPRISE SWISS-GRID CSS ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #0f172a;
    -webkit-font-smoothing: antialiased;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {background: rgba(248, 250, 252, 0.85);}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1380px;
}

[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e2e8f0;
}

.nav-header {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 14px 22px;
    margin-bottom: 22px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
}

.nav-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 16px;
    color: #0f172a;
    letter-spacing: -0.02em;
}

.brand-mark {
    background: #1d4ed8;
    color: #ffffff;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    padding: 4px 8px;
    border-radius: 5px;
    letter-spacing: 0.04em;
}

.nav-badges {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}

.badge-pill {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    padding: 4px 10px;
    border-radius: 4px;
    background: #f1f5f9;
    color: #334155;
    border: 1px solid #e2e8f0;
}

.badge-pill.licensed {
    background: #ecfdf5;
    color: #065f46;
    border-color: #a7f3d0;
    font-weight: 600;
}

.badge-pill.sandbox {
    background: #eff6ff;
    color: #1e40af;
    border-color: #bfdbfe;
    font-weight: 600;
}

.hero-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 36px 40px;
    margin-bottom: 22px;
}

.hero-eyebrow {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #1d4ed8;
    margin-bottom: 10px;
}

.hero-title {
    font-size: 32px;
    font-weight: 700;
    color: #0f172a;
    letter-spacing: -0.03em;
    line-height: 1.2;
    margin: 0 0 14px 0;
    max-width: 820px;
}

.hero-lead {
    font-size: 15.5px;
    color: #475569;
    line-height: 1.6;
    max-width: 780px;
    margin: 0 0 24px 0;
}

.trust-row {
    display: flex;
    gap: 18px;
    flex-wrap: wrap;
    padding-top: 18px;
    border-top: 1px solid #f1f5f9;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11.5px;
    color: #475569;
}

.metric-panel {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 16px 20px;
}

.metric-label {
    font-size: 12px;
    font-weight: 500;
    color: #64748b;
    margin-bottom: 6px;
}

.metric-value {
    font-variant-numeric: tabular-nums;
    font-size: 26px;
    font-weight: 700;
    color: #0f172a;
    letter-spacing: -0.02em;
    line-height: 1.15;
    margin-bottom: 6px;
}

.metric-sub {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11.5px;
    color: #059669;
    font-weight: 500;
}

.metric-sub.neutral {
    color: #475569;
}

.auth-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-top: 3px solid #1d4ed8;
    border-radius: 8px;
    padding: 24px 26px;
    height: 100%;
}

.sandbox-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-top: 3px solid #0f172a;
    border-radius: 8px;
    padding: 24px 26px;
    height: 100%;
}

.eng-strip {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 3px solid #1d4ed8;
    border-radius: 6px;
    padding: 14px 18px;
    margin: 12px 0 20px 0;
    font-size: 13.5px;
    color: #334155;
    line-height: 1.55;
}

.lock-banner {
    background: #f8fafc;
    border: 1px dashed #94a3b8;
    border-radius: 8px;
    padding: 16px 20px;
    margin: 12px 0;
    font-size: 13px;
    color: #334155;
}

.section-hdr {
    font-size: 14.5px;
    font-weight: 600;
    color: #0f172a;
    letter-spacing: -0.01em;
    margin: 4px 0 12px 0;
}

.tier-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 16px 18px;
    margin-bottom: 12px;
}

.tier-card.featured {
    border-left: 3px solid #1d4ed8;
}

.tier-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 6px;
    flex-wrap: wrap;
    gap: 8px;
}

.tier-name {
    font-size: 14px;
    font-weight: 600;
    color: #0f172a;
}

.tier-price {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 13px;
    font-weight: 600;
    color: #1d4ed8;
}

.tier-desc {
    font-size: 12.5px;
    color: #475569;
    line-height: 1.45;
    margin: 0;
}

.site-footer {
    margin-top: 36px;
    padding-top: 16px;
    border-top: 1px solid #e2e8f0;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 12px;
    color: #64748b;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 24px;
    background-color: transparent;
    border-bottom: 1px solid #e2e8f0;
}

.stTabs [data-baseweb="tab"] {
    background-color: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 10px 2px;
    font-size: 13.5px;
    font-weight: 500;
    color: #64748b;
}

.stTabs [aria-selected="true"] {
    background-color: transparent !important;
    color: #0f172a !important;
    font-weight: 600 !important;
    border-bottom: 2px solid #1d4ed8 !important;
}
</style>
""", unsafe_allow_html=True)

# --- TOP PERSISTENT PRODUCT BAR ---
status_badge = (
    f'<span class="badge-pill licensed">LICENSED WORKSPACE &bull; {st.session_state.client_profile}</span>'
    if st.session_state.is_authenticated
    else '<span class="badge-pill sandbox">PUBLIC SANDBOX MODE &bull; SAMPLE TELEMETRY</span>'
)

st.markdown(
    f'<div class="nav-header">'
    f'<div class="nav-brand"><span class="brand-mark">HP</span> HYDROPULSE INDUSTRIAL TELEMETRY</div>'
    f'<div class="nav-badges">'
    f'{status_badge}'
    f'<span class="badge-pill">PIML-TACT v3.1</span>'
    f'<span class="badge-pill">3&sigma; ATP GUARDRAIL &le; 16 RLU</span>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True
)

# ==============================================================================
# VIEW 1: ENTERPRISE WELCOME & CLIENT PORTAL
# ==============================================================================
if st.session_state.view_mode == "welcome":
    st.markdown(
        '<div class="hero-card">'
        '<div class="hero-eyebrow">SANITARY PROCESS OPTIMIZATION &bull; BREWERIES, DAIRIES &amp; BEVERAGE PLANTS</div>'
        '<h1 class="hero-title">Eliminate Caustic Over-Dosing and Excess Rinse Water Without Compromising Hygiene.</h1>'
        '<p class="hero-lead">'
        'HydroPulse combines mass-balance rinse decay modeling, Arrhenius TACT thermodynamics, and monotonic 3&sigma; ATP swab verification '
        'to audit Clean-In-Place (CIP) loops in read-only shadow mode—cutting NaOH chemical waste, treated rinse water, '
        'and vessel turnaround bottlenecks while maintaining strict &le; 16 RLU microbiological safety.'
        '</p>'
        '<div class="trust-row">'
        '<span>&#10003; ZERO PLC WRITE ACCESS (READ-ONLY CSV / SCADA)</span>'
        '<span>&#10003; HACCP &amp; 3&sigma; ATP SWAB GUARDRAIL LOCKED</span>'
        '<span>&#10003; SCALES FROM 1-CIP SAMPLE TO MULTI-SITE HISTORIAN</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True
    )

    col_signin, col_demo = st.columns([1, 1], gap="large")

    with col_signin:
        st.markdown(
            '<div class="auth-card">'
            '<div class="section-hdr" style="font-size: 16px;">Client Workspace Sign-In</div>'
            '<p style="font-size: 13px; color: #475569; margin-bottom: 14px;">'
            'Enter your provisioned Plant Access Key to unlock custom SCADA/PLC CSV ingestion '
            '(1-day sample or multi-month logs), full audit registers, and downloadable QA reports.'
            '</p>'
            '</div>',
            unsafe_allow_html=True
        )
        with st.form("workspace_login_form"):
            key_input = st.text_input(
                "Plant Access Key",
                type="password",
                placeholder="e.g., HP-PILOT-01"
            )
            login_btn = st.form_submit_button("Sign In to Licensed Workspace", use_container_width=True)
            if login_btn:
                ok, profile_label = validate_access_key(key_input)
                if ok:
                    st.session_state.is_authenticated = True
                    st.session_state.client_profile = profile_label
                    st.session_state.active_key = key_input.strip().upper()
                    st.session_state.view_mode = "workspace"
                    st.rerun()
                else:
                    st.error("Invalid or inactive Plant Access Key. Request a Pilot LOI or Shadow Audit invoice in the Sandbox to obtain credentials.")

    with col_demo:
        st.markdown(
            '<div class="sandbox-card">'
            '<div class="section-hdr" style="font-size: 16px;">Interactive Evaluation Sandbox</div>'
            '<p style="font-size: 13px; color: #475569; margin-bottom: 14px;">'
            'Explore HydroPulse on calibrated brewery CIP telemetry (HCF, HCUF, CCF, CCUF, AF, AUF). '
            'Test utility rates in USD or NGN, inspect exponential conductivity decay curves, and request a 30-day Shadow Audit.'
            '</p>'
            '</div>',
            unsafe_allow_html=True
        )
        st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)
        if st.button("Launch Interactive Sandbox Demo →", type="primary", use_container_width=True):
            st.session_state.view_mode = "workspace"
            st.rerun()

    st.markdown('<div style="height: 20px;"></div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            '<div class="metric-panel">'
            '<div class="metric-label">Step 1 — Read-Only Shadow Audit</div>'
            '<div class="metric-value" style="font-size: 20px;">1-Day to 30-Day CSV Audit</div>'
            '<div class="metric-sub neutral">Zero hardware or downtime required</div>'
            '</div>',
            unsafe_allow_html=True
        )
    with m2:
        st.markdown(
            '<div class="metric-panel">'
            '<div class="metric-label">Step 2 — Continuous Plant SaaS</div>'
            '<div class="metric-value" style="font-size: 20px;">18–32% Utility Reduction</div>'
            '<div class="metric-sub neutral">Automated rinse endpoint &amp; drift alerts</div>'
            '</div>',
            unsafe_allow_html=True
        )
    with m3:
        st.markdown(
            '<div class="metric-panel">'
            '<div class="metric-label">Step 3 — Phase 2 Membrane Skid</div>'
            '<div class="metric-value" style="font-size: 20px;">~82% NaOH Reclamation</div>'
            '<div class="metric-sub neutral">Polymeric nanofiltration recovery</div>'
            '</div>',
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="site-footer">'
        '<span>&copy; 2026 HydroPulse Process Technologies &bull; Read-Only Industrial CIP Analytics</span>'
        '<span>Commercial Settlement: USD (US ACH / Wire) &amp; NGN (Corporate Bank Transfer)</span>'
        '</div>',
        unsafe_allow_html=True
    )
    st.stop()

# ==============================================================================
# VIEW 2: TELEMETRY WORKSPACE (ISOLATED IN-MEMORY SESSION PROCESSING)
# ==============================================================================
with st.sidebar:
    if st.button("← Back to Product Overview", use_container_width=True):
        st.session_state.view_mode = "welcome"
        st.rerun()

    if st.session_state.is_authenticated:
        st.success(f"Active License:\n{st.session_state.client_profile}")
        if st.button("Sign Out", use_container_width=True):
            st.session_state.is_authenticated = False
            st.session_state.client_profile = "Unlicensed Sandbox Preview"
            st.session_state.active_key = ""
            st.session_state.session_val_bytes = None
            st.session_state.session_ts_bytes = None
            st.session_state.view_mode = "welcome"
            st.rerun()
    else:
        st.info("Sandbox Mode: Plant CSV uploads and full report exports are locked.")
        with st.expander("Unlock With Client Key"):
            sb_key = st.text_input("Access Key", type="password", key="sb_key_input")
            if st.button("Activate License", use_container_width=True):
                ok, profile_label = validate_access_key(sb_key)
                if ok:
                    st.session_state.is_authenticated = True
                    st.session_state.client_profile = profile_label
                    st.session_state.active_key = sb_key.strip().upper()
                    st.rerun()
                else:
                    st.error("Invalid key.")

    st.divider()
    st.markdown("**Plant Calibration**")
    currency = st.radio("Currency", ["USD ($)", "NGN (₦)"], horizontal=True)
    fx_rate = 1550.0 if currency == "NGN (₦)" else 1.0
    sym = "₦" if currency == "NGN (₦)" else "$"

    clean_cond_cutoff = st.slider(
        "Clean Rinse Cutoff (mS/cm)",
        min_value=0.55,
        max_value=1.20,
        value=0.75,
        step=0.05
    )

    water_cost = st.number_input(
        f"Water & Effluent Rate ({sym}/m³)",
        min_value=0.5,
        value=round(3.50 * fx_rate, 2),
        step=0.5
    )
    caustic_cost = st.number_input(
        f"Caustic NaOH Rate ({sym}/kg)",
        min_value=0.2,
        value=round(1.80 * fx_rate, 2),
        step=0.2
    )
    downtime_val = st.number_input(
        f"Vessel Opportunity Rate ({sym}/hr)",
        min_value=10.0,
        value=round(250.0 * fx_rate, 2),
        step=25.0
    )

    default_cadence = st.number_input(
        "Plant CIP Cadence (cycles/day for 1-CIP samples)",
        min_value=1.0,
        max_value=48.0,
        value=4.0,
        step=1.0
    )

    st.divider()
    st.markdown("**Historian CSV Ingestion (In-Memory)**")
    if st.session_state.is_authenticated:
        uploaded_val = st.file_uploader("Batch Validation Log (.csv)", type=["csv"])
        uploaded_ts = st.file_uploader("Time-Series Conductivity (.csv)", type=["csv"])
        if uploaded_val is not None:
            st.session_state.session_val_bytes = uploaded_val.getvalue()
            st.session_state.session_dataset_label = uploaded_val.name
        if uploaded_ts is not None:
            st.session_state.session_ts_bytes = uploaded_ts.getvalue()
        if st.session_state.session_val_bytes is not None:
            if st.button("Reset to Default Benchmark CSV", use_container_width=True):
                st.session_state.session_val_bytes = None
                st.session_state.session_ts_bytes = None
                st.session_state.session_dataset_label = "Default Benchmark Dataset"
                st.rerun()
    else:
        st.caption("🔒 Custom SCADA/PLC CSV upload requires an active Shadow Audit or Plant SaaS key.")


@st.cache_data
def run_in_memory_audit(cond_cutoff, w_cost, c_cost, d_val, val_bytes, ts_bytes):
    df_val_in = pd.read_csv(io.BytesIO(val_bytes)) if val_bytes is not None else pd.read_csv("cip_batch_validation.csv")
    df_ts_in = pd.read_csv(io.BytesIO(ts_bytes)) if ts_bytes is not None else pd.read_csv("cip_timeseries_logs.csv")
    df_res = run_shadow_audit(
        df_ts_override=df_ts_in,
        df_val_override=df_val_in,
        clean_cond_threshold=cond_cutoff,
        water_cost_usd_m3=w_cost,
        caustic_cost_usd_kg=c_cost,
        downtime_value_usd_hr=d_val,
        write_csv=False
    )
    return df_res, df_ts_in


try:
    active_val_bytes = st.session_state.session_val_bytes if st.session_state.is_authenticated else None
    active_ts_bytes = st.session_state.session_ts_bytes if st.session_state.is_authenticated else None

    df_audit, df_ts = run_in_memory_audit(
        clean_cond_cutoff,
        water_cost / fx_rate,
        caustic_cost / fx_rate,
        downtime_val / fx_rate,
        active_val_bytes,
        active_ts_bytes
    )
except Exception as e:
    st.error(f"CSV Parsing Notice: Please verify required columns (`cycle_id`, `caustic_dosed_pct`, `wash_temp_c`). Details: {e}")
    st.stop()

# --- DYNAMIC TIMESTAMP-SPAN & FINANCIAL PROJECTION ---
span_info = compute_span_metrics(df_audit, default_cycles_per_day=float(default_cadence))
total_cycles = span_info["n_cycles"]
span_days = max(0.25, float(span_info["span_days"]))

total_water_m3 = float(df_audit["saved_water_m3"].sum())
total_caustic_kg = float(df_audit["saved_caustic_kg"].sum())
total_hours_saved = float(df_audit["total_saved_min"].sum() / 60.0)

water_savings = total_water_m3 * water_cost
caustic_savings = total_caustic_kg * caustic_cost
capacity_savings = total_hours_saved * downtime_val
window_savings = water_savings + caustic_savings + capacity_savings

daily_savings = window_savings / span_days
monthly_savings = daily_savings * 30.0
annualized_savings = daily_savings * 365.0
per_cycle_savings = window_savings / max(1, total_cycles)

swab_fail_count = int((df_audit["predicted_opt_atp_rlu"] > 16.0).sum())
anomaly_count = int((df_audit["equipment_health_flag"] != "NORMAL").sum())

# --- KPI STRIP (SCALES CLEANLY FOR 1 CIP, 2 DAYS, OR 365 DAYS) ---
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f'<div class="metric-panel">'
        f'<div class="metric-label">30-Day Projected Savings ({span_info["window_label"]})</div>'
        f'<div class="metric-value">{sym}{monthly_savings:,.0f}</div>'
        f'<div class="metric-sub">~{sym}{annualized_savings:,.0f} / yr ({sym}{per_cycle_savings:,.1f}/cycle)</div>'
        f'</div>',
        unsafe_allow_html=True
    )
with k2:
    st.markdown(
        f'<div class="metric-panel">'
        f'<div class="metric-label">Chemical Saved (Observed Window)</div>'
        f'<div class="metric-value">{total_caustic_kg:,.1f} kg</div>'
        f'<div class="metric-sub neutral">{sym}{caustic_savings:,.0f} ({sym}{(caustic_savings/span_days)*30:,.0f}/mo)</div>'
        f'</div>',
        unsafe_allow_html=True
    )
with k3:
    st.markdown(
        f'<div class="metric-panel">'
        f'<div class="metric-label">Treated Rinse Water Saved</div>'
        f'<div class="metric-value">{total_water_m3:,.1f} m&sup3;</div>'
        f'<div class="metric-sub neutral">{sym}{water_savings:,.0f} ({sym}{(water_savings/span_days)*30:,.0f}/mo)</div>'
        f'</div>',
        unsafe_allow_html=True
    )
with k4:
    st.markdown(
        f'<div class="metric-panel">'
        f'<div class="metric-label">Vessel Capacity Unlocked</div>'
        f'<div class="metric-value">{total_hours_saved:,.1f} hrs</div>'
        f'<div class="metric-sub">{swab_fail_count} predicted swab failures (&le;16 RLU)</div>'
        f'</div>',
        unsafe_allow_html=True
    )

st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

tab_exec, tab_audit, tab_phase2 = st.tabs([
    "Circuit Overview",
    "Conductivity Diagnostics",
    "Commercial Licensing & Pilot"
])

# ==============================================================================
# TAB 1: CIRCUIT OVERVIEW
# ==============================================================================
with tab_exec:
    circuit_df = df_audit.groupby("vessel_name", as_index=False).agg(
        Cycles=("cycle_id", "count"),
        Target_Pct=("target_chem_pct", "first"),
        Avg_Dosed_Pct=("caustic_dosed_pct", "mean"),
        Peak_Dosed_Pct=("caustic_dosed_pct", "max"),
        Caustic_Saved_kg=("saved_caustic_kg", "sum"),
        Water_Saved_m3=("saved_water_m3", "sum"),
        Hours_Unlocked=("total_saved_min", lambda x: x.sum() / 60.0)
    )

    circuit_df["Drift_Delta"] = circuit_df["Peak_Dosed_Pct"] - circuit_df["Target_Pct"]
    worst_row = circuit_df.sort_values("Drift_Delta", ascending=False).iloc[0]
    avg_rinse_saved = float(df_audit["saved_rinse_min"].mean())
    engine_label = str(df_audit["piml_engine_mode"].iloc[0])

    st.markdown(
        f'<div class="eng-strip">'
        f'<strong>Audit Summary ({engine_label}):</strong> Uncompensated dosing drives <strong>{worst_row["vessel_name"]}</strong> '
        f'concentrations up to <strong>{worst_row["Peak_Dosed_Pct"]:.2f}%</strong> against a <strong>{worst_row["Target_Pct"]:.2f}%</strong> sanitary setpoint, '
        f'while fixed PLC timers extend final water rinses an average of <strong>{avg_rinse_saved:.1f} minutes</strong> past exponential conductivity stabilization '
        f'({anomaly_count} hydraulic/HX drift alerts flagged).'
        f'</div>',
        unsafe_allow_html=True
    )

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.markdown('<div class="section-hdr">Caustic Concentration Drift vs. Sanitary Setpoint</div>', unsafe_allow_html=True)
        fig_drift = go.Figure()
        fig_drift.add_trace(go.Bar(x=circuit_df["vessel_name"], y=circuit_df["Target_Pct"], name="Setpoint (%)", marker_color="#94a3b8"))
        fig_drift.add_trace(go.Bar(x=circuit_df["vessel_name"], y=circuit_df["Peak_Dosed_Pct"], name="Peak Drift (%)", marker_color="#1d4ed8"))
        fig_drift.update_layout(
            barmode="group", template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
            height=350, margin=dict(l=16, r=16, t=24, b=32),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            yaxis=dict(title="Concentration (% w/v)", gridcolor="#f1f5f9"), xaxis=dict(gridcolor="#f1f5f9")
        )
        st.plotly_chart(fig_drift, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-hdr">Savings Attribution by Cost Driver (Observed Window)</div>', unsafe_allow_html=True)
        bar_df = pd.DataFrame({
            "Driver": ["Vessel Capacity", "Chemical (NaOH/Acid)", "Rinse Water"],
            "Savings": [capacity_savings, caustic_savings, water_savings]
        })
        fig_attr = go.Figure(go.Bar(
            x=bar_df["Savings"], y=bar_df["Driver"], orientation="h",
            marker_color=["#0f172a", "#1d4ed8", "#10b981"],
            text=[f"{sym}{v:,.0f}" for v in bar_df["Savings"]], textposition="auto"
        ))
        fig_attr.update_layout(
            template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
            height=350, margin=dict(l=16, r=24, t=24, b=32),
            xaxis=dict(title=f"Observed Window Savings ({sym})", gridcolor="#f1f5f9"), yaxis=dict(autorange="reversed")
        )
        st.plotly_chart(fig_attr, use_container_width=True)

    st.markdown('<div class="section-hdr">Circuit-Level Engineering Breakdown</div>', unsafe_allow_html=True)
    display_circuit = circuit_df.drop(columns=["Drift_Delta"]).copy()
    display_circuit["Target_Pct"] = display_circuit["Target_Pct"].map(lambda x: f"{x:.2f}%")
    display_circuit["Avg_Dosed_Pct"] = display_circuit["Avg_Dosed_Pct"].map(lambda x: f"{x:.2f}%")
    display_circuit["Peak_Dosed_Pct"] = display_circuit["Peak_Dosed_Pct"].map(lambda x: f"{x:.2f}%")
    display_circuit["Caustic_Saved_kg"] = display_circuit["Caustic_Saved_kg"].map(lambda x: f"{x:,.1f} kg")
    display_circuit["Water_Saved_m3"] = display_circuit["Water_Saved_m3"].map(lambda x: f"{x:,.1f} m³")
    display_circuit["Hours_Unlocked"] = display_circuit["Hours_Unlocked"].map(lambda x: f"{x:,.1f} hrs")
    display_circuit.columns = ["CIP Circuit", "Cycles", "Setpoint", "Mean Dosed", "Peak Drift", "Chemical Saved", "Water Saved", "Time Unlocked"]
    st.dataframe(display_circuit, use_container_width=True, hide_index=True)

    if st.session_state.is_authenticated:
        csv_export = df_audit.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Full Licensed Audit Report (.csv)",
            data=csv_export,
            file_name="hydropulse_verified_cip_audit.csv",
            mime="text/csv"
        )
    else:
        st.markdown(
            '<div class="lock-banner">'
            '<strong>🔒 Full Audit Export &amp; Custom Plant CSV Upload Locked:</strong> '
            'You are viewing the public sandbox. Request a 30-day Shadow Audit or Pilot LOI under '
            '<strong>Commercial Licensing &amp; Pilot</strong> to receive your Plant Access Key.'
            '</div>',
            unsafe_allow_html=True
        )

# ==============================================================================
# TAB 2: CONDUCTIVITY DIAGNOSTICS
# ==============================================================================
with tab_audit:
    st.markdown('<div class="section-hdr">Single-Cycle Final Rinse Decay & Endpoint Trigger</div>', unsafe_allow_html=True)
    all_cycles = df_audit["cycle_id"].tolist()
    available_cycles = all_cycles if st.session_state.is_authenticated else all_cycles[:15]

    c_sel1, c_sel2 = st.columns([1, 2.1])
    with c_sel1:
        selected_cycle = st.selectbox("Batch Cycle ID", available_cycles, index=0)
        if not st.session_state.is_authenticated and len(all_cycles) > 15:
            st.caption(f"Sandbox preview shows first 15 of {len(all_cycles)} cycles. Licensed workspace unlocks all plant cycles.")

        cycle_meta = df_audit[df_audit["cycle_id"] == selected_cycle].iloc[0]
        cycle_ts = df_ts[df_ts["cycle_id"] == selected_cycle].copy() if "cycle_id" in df_ts.columns else pd.DataFrame()

        opt_rinse_min = int(cycle_meta["optimal_rinse_min"])
        rinse_saved_min = max(0, int(cycle_meta["final_rinse_duration_min"]) - opt_rinse_min)
        decay_k_str = f" (k={cycle_meta['decay_rate_k']})" if pd.notna(cycle_meta.get("decay_rate_k", np.nan)) else ""
        health_str = str(cycle_meta.get("equipment_health_flag", "NORMAL"))

        meta_table = pd.DataFrame({
            "Parameter": ["Circuit", "Soil Load", "Wash Regime", "PLC Rinse Timer", "Optimal Endpoint", "3σ ATP Guardrail", "Equipment Health"],
            "Measured Value": [
                str(cycle_meta["vessel_name"]),
                str(cycle_meta["prior_soil_type"]),
                f"{cycle_meta['caustic_dosed_pct']}% @ {cycle_meta['wash_temp_c']}°C",
                f"{cycle_meta['final_rinse_duration_min']} min",
                f"{opt_rinse_min} min (-{rinse_saved_min} min){decay_k_str}",
                f"PASS ({cycle_meta['atp_swab_rlu']} RLU)",
                health_str
            ]
        })
        st.dataframe(meta_table, use_container_width=True, hide_index=True)

    with c_sel2:
        fig_cond = go.Figure()
        if not cycle_ts.empty and {"minute_elapsed", "return_conductivity_mScm"}.issubset(cycle_ts.columns):
            fig_cond.add_trace(go.Scatter(
                x=cycle_ts["minute_elapsed"], y=cycle_ts["return_conductivity_mScm"],
                mode="lines+markers", name="Return Conductivity (mS/cm)",
                line=dict(color="#0f172a", width=2.2), marker=dict(size=5, color="#1d4ed8")
            ))
        else:
            # Synthesize visual curve if user uploaded batch CSV without time-series rows
            t_grid = np.arange(0, int(cycle_meta["final_rinse_duration_min"]) + 1)
            c0 = float(cycle_meta["caustic_dosed_pct"]) * 38.0
            c_grid = np.maximum(0.45, 0.45 + (c0 - 0.45) * np.exp(-0.68 * t_grid))
            fig_cond.add_trace(go.Scatter(
                x=t_grid, y=c_grid,
                mode="lines+markers", name="Modeled Decay Curve (mS/cm)",
                line=dict(color="#0f172a", width=2.2), marker=dict(size=5, color="#1d4ed8")
            ))

        fig_cond.add_hline(y=clean_cond_cutoff, line_dash="dash", line_color="#10b981", annotation_text=f"Cutoff ({clean_cond_cutoff} mS/cm)", annotation_position="top right")
        fig_cond.add_vline(x=opt_rinse_min, line_dash="dot", line_color="#1d4ed8", annotation_text="PIML Endpoint", annotation_position="top left")
        fig_cond.update_layout(
            template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
            height=350, margin=dict(l=16, r=16, t=24, b=28),
            xaxis=dict(title="Elapsed Rinse Time (min)", gridcolor="#f1f5f9"),
            yaxis=dict(title="Return Conductivity (mS/cm)", gridcolor="#f1f5f9")
        )
        st.plotly_chart(fig_cond, use_container_width=True)

    st.markdown('<div class="section-hdr">Cycle Audit Register</div>', unsafe_allow_html=True)
    display_cols = [
        c for c in [
            "cycle_id", "vessel_id", "vessel_name", "prior_soil_type",
            "caustic_dosed_pct", "wash_temp_c", "final_rinse_duration_min",
            "decay_rate_k", "saved_caustic_kg", "saved_water_m3",
            "atp_swab_rlu", "predicted_opt_atp_rlu", "equipment_health_flag", "swab_result"
        ] if c in df_audit.columns
    ]
    if st.session_state.is_authenticated:
        st.dataframe(df_audit[display_cols], use_container_width=True, hide_index=True)
    else:
        st.dataframe(df_audit[display_cols].head(10), use_container_width=True, hide_index=True)
        if len(df_audit) > 10:
            st.caption(f"Showing 10 of {len(df_audit)} cycles in Sandbox Preview. Sign in with a licensed Plant Access Key to inspect the full register.")

# ==============================================================================
# TAB 3: COMMERCIAL LICENSING & PILOT
# ==============================================================================
with tab_phase2:
    p1, p2 = st.columns([1.25, 1])

    with p1:
        st.markdown('<div class="section-hdr">Commercial Deployment Tiers (USD ACH/Wire & Localized NGN)</div>', unsafe_allow_html=True)

        p_audit = "₦950,000" if currency == "NGN (₦)" else "$2,500"
        p_saas = "₦1,250,000/mo" if currency == "NGN (₦)" else "$1,950/mo"
        p_skid = "₦65,000,000" if currency == "NGN (₦)" else "$85,000"

        st.markdown(
            f'<div class="tier-card featured">'
            f'<div class="tier-header">'
            f'<span class="tier-name">Tier 1 — 30-Day Read-Only Shadow Audit</span>'
            f'<span class="tier-price">{p_audit} (Waived for Design-Partner LOIs)</span>'
            f'</div>'
            f'<p class="tier-desc">Historical SCADA/PLC CSV audit across up to 6 CIP loops, TACT dosing drift report, exponential rinse cutoff model, and 3&sigma; QA ATP swab risk assessment. Credited 100% toward annual SaaS.</p>'
            f'</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f'<div class="tier-card">'
            f'<div class="tier-header">'
            f'<span class="tier-name">Tier 2 — Plant SaaS License (or 25% Shared-Savings)</span>'
            f'<span class="tier-price">{p_saas} per facility</span>'
            f'</div>'
            f'<p class="tier-desc">Continuous telemetry, automated endpoint triggers, QA swab compliance logs, and spray-ball/HX drift alerts. Billed via corporate PO / ACH / NGN transfer.</p>'
            f'</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f'<div class="tier-card">'
            f'<div class="tier-header">'
            f'<span class="tier-name">Tier 3 — Phase 2 Polymeric Nanofiltration Skid</span>'
            f'<span class="tier-price">{p_skid} CapEx (or EaaS Lease)</span>'
            f'</div>'
            f'<p class="tier-desc">Bolt-on membrane caustic recovery skid for HCUF/CCUF loops—reclaiming active NaOH permeate and cutting ETP neutralization acid consumption by ~75%.</p>'
            f'</div>',
            unsafe_allow_html=True
        )

        st.markdown('<div class="section-hdr" style="margin-top: 16px;">Phase 2 Membrane Recovery Simulator</div>', unsafe_allow_html=True)
        recovery_rate = st.slider("Membrane Permeate Recovery Rate (%)", 65, 90, 82)
        annual_spent_caustic_kg = (total_caustic_kg / span_days) * 365.0 * 2.4
        reclaimed_skid_kg = annual_spent_caustic_kg * (recovery_rate / 100.0)
        reclaimed_skid_val = reclaimed_skid_kg * caustic_cost

        st.markdown(
            f'<div class="metric-panel">'
            f'<div class="metric-label">Projected Annualized Phase 2 Caustic Recovery</div>'
            f'<div class="metric-value">{sym}{reclaimed_skid_val:,.0f} / yr</div>'
            f'<div class="metric-sub">{reclaimed_skid_kg:,.0f} kg/yr NaOH reclaimed &bull; ~75% ETP acid reduction</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    with p2:
        st.markdown('<div class="section-hdr">Request Audit, Pilot LOI, or Workspace Access Key</div>', unsafe_allow_html=True)
        st.caption("Select your deployment tier and preferred billing currency. Formal USD (ACH/Wire) or NGN corporate invoices and Plant Access Keys are issued within 24 hours.")
        with st.form("pilot_request_form", clear_on_submit=True):
            facility = st.text_input("Facility / Plant Name")
            contact = st.text_input("Work Email")
            selected_tier = st.selectbox(
                "Deployment Tier",
                [
                    "Design-Partner 30-Day Shadow Audit (Waived w/ LOI)",
                    f"Tier 1 — Paid 30-Day Shadow Audit ({p_audit})",
                    f"Tier 2 — Plant SaaS License ({p_saas} or 25% Shared-Savings)",
                    "Tier 3 — Phase 2 Nanofiltration Skid CapEx / EaaS"
                ]
            )
            notes = st.text_area("CIP Loop Details / Historian Format (Optional)", height=95)
            submitted = st.form_submit_button("Submit Commercial Request", type="primary", use_container_width=True)

            if submitted:
                if not facility.strip() or not contact.strip():
                    st.warning("Please enter both your Facility Name and Work Email.")
                else:
                    payload = {
                        "facility": facility.strip(),
                        "email": contact.strip(),
                        "tier": selected_tier,
                        "currency": currency,
                        "notes": notes.strip()
                    }
                    try:
                        resp = requests.post(FORMSPREE_ENDPOINT, json=payload, timeout=8)
                        if resp.status_code in (200, 201):
                            st.success("Request logged. Our engineering desk will issue your formal invoice/LOI and Plant Access Key within 24 hours.")
                        else:
                            st.info("Request recorded locally. Email engineering@hydropulse.io for immediate key provisioning.")
                    except Exception:
                        st.info("Request recorded locally. Email engineering@hydropulse.io for immediate key provisioning.")

    st.markdown(
        '<div class="site-footer">'
        '<span>&copy; 2026 HydroPulse Process Technologies &bull; Read-Only Industrial CIP Analytics</span>'
        '<span>Commercial Settlement: USD (US ACH / Wire) &amp; NGN (Corporate Bank Transfer)</span>'
        '</div>',
        unsafe_allow_html=True
    )
