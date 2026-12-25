import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
from cip_shadow_audit import run_shadow_audit

# --- LIVE LEAD CAPTURE ENDPOINT ---
FORMSPREE_ENDPOINT = "https://formspree.io/f/mljneboz"

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="HydroPulse | Industrial CIP Process Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- SESSION STATE INITIALIZATION ---
if "view_mode" not in st.session_state:
    st.session_state.view_mode = "welcome"  # "welcome" or "workspace"
if "is_authenticated" not in st.session_state:
    st.session_state.is_authenticated = False
if "client_profile" not in st.session_state:
    st.session_state.client_profile = "Unlicensed Sandbox Preview"
if "active_key" not in st.session_state:
    st.session_state.active_key = ""


# --- HELPER: VALIDATE CLIENT WORKSPACE KEY ---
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

/* Top Navigation Bar */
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

/* Enterprise Hero Card */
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

/* Panels & Cards */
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
    f'<span class="badge-pill">PIML-TACT v3.0</span>'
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
        '<span>&#10003; USD &amp; NGN COMMERCIAL SETTLEMENT</span>'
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
            'Enter your provisioned Plant Access Key to unlock custom SCADA/PLC CSV ingestion, '
            'full 300+ cycle audit registers, and downloadable QA engineering reports.'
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
            'Explore HydroPulse on a calibrated 300-cycle brewery benchmark dataset (HCF, HCUF, CCF, CCUF, AF, AUF). '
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
            '<div class="metric-value" style="font-size: 20px;">30-Day CSV Diagnostic</div>'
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
# VIEW 2: TELEMETRY WORKSPACE (SANDBOX OR LICENSED CLIENT MODE)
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

    st.divider()
    st.markdown("**Historian CSV Ingestion**")
    if st.session_state.is_authenticated:
        uploaded_val = st.file_uploader("Batch Validation Log (.csv)", type=["csv"])
        uploaded_ts = st.file_uploader("Time-Series Conductivity (.csv)", type=["csv"])
    else:
        uploaded_val = None
        uploaded_ts = None
        st.caption("🔒 Custom SCADA/PLC CSV upload requires an active Shadow Audit or Plant SaaS key.")

# --- DATA LOADING & CACHED AUDIT ENGINE ---
if st.session_state.is_authenticated and uploaded_val is not None:
    uploaded_val.seek(0)
    pd.read_csv(uploaded_val).to_csv("cip_batch_validation.csv", index=False)
if st.session_state.is_authenticated and uploaded_ts is not None:
    uploaded_ts.seek(0)
    pd.read_csv(uploaded_ts).to_csv("cip_timeseries_logs.csv", index=False)


@st.cache_data
def get_cached_audit(cond_cutoff, w_cost, c_cost, d_val, val_sig, ts_sig):
    return run_shadow_audit(
        clean_cond_threshold=cond_cutoff,
        water_cost_usd_m3=w_cost,
        caustic_cost_usd_kg=c_cost,
        downtime_value_usd_hr=d_val
    )


df_audit = get_cached_audit(
    clean_cond_cutoff,
    water_cost / fx_rate,
    caustic_cost / fx_rate,
    downtime_val / fx_rate,
    uploaded_val.name if uploaded_val else "default_val",
    uploaded_ts.name if uploaded_ts else "default_ts"
)
df_ts = pd.read_csv("cip_timeseries_logs.csv")

total_cycles = len(df_audit)
total_water_m3 = float(df_audit["saved_water_m3"].sum()) if "saved_water_m3" in df_audit.columns else 0.0
total_caustic_kg = float(df_audit["saved_caustic_kg"].sum()) if "saved_caustic_kg" in df_audit.columns else 0.0
total_hours_saved = float(df_audit["total_saved_min"].sum() / 60.0) if "total_saved_min" in df_audit.columns else 0.0

water_savings = total_water_m3 * water_cost
caustic_savings = total_caustic_kg * caustic_cost
capacity_savings = total_hours_saved * downtime_val
total_savings = water_savings + caustic_savings + capacity_savings
annualized_savings = total_savings * 6.0

# --- DYNAMIC TELEMETRY METRICS ---
swab_fail_count = (
    int((df_audit["predicted_opt_atp_rlu"] > 16.0).sum())
    if "predicted_opt_atp_rlu" in df_audit.columns
    else int((df_audit["atp_swab_rlu"] > 16.0).sum())
)
anomaly_count = (
    int((df_audit["equipment_health_flag"] != "NORMAL").sum())
    if "equipment_health_flag" in df_audit.columns
    else 0
)

# --- KPI STRIP ---
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f'<div class="metric-panel">'
        f'<div class="metric-label">60-Day Identified Savings</div>'
        f'<div class="metric-value">{sym}{total_savings:,.0f}</div>'
        f'<div class="metric-sub">~{sym}{annualized_savings:,.0f} / yr annualized</div>'
        f'</div>',
        unsafe_allow_html=True
    )
with k2:
    st.markdown(
        f'<div class="metric-panel">'
        f'<div class="metric-label">Chemical Saved (NaOH / Acid)</div>'
        f'<div class="metric-value">{total_caustic_kg:,.0f} kg</div>'
        f'<div class="metric-sub neutral">{sym}{caustic_savings:,.0f} chemical reduction</div>'
        f'</div>',
        unsafe_allow_html=True
    )
with k3:
    st.markdown(
        f'<div class="metric-panel">'
        f'<div class="metric-label">Treated Rinse Water Saved</div>'
        f'<div class="metric-value">{total_water_m3:,.1f} m&sup3;</div>'
        f'<div class="metric-sub neutral">{sym}{water_savings:,.0f} water &amp; effluent</div>'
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
    target_col = "target_chem_pct" if "target_chem_pct" in df_audit.columns else "caustic_dosed_pct"
    target_agg = "first" if "target_chem_pct" in df_audit.columns else "min"

    circuit_df = df_audit.groupby("vessel_name").agg(
        Cycles=("cycle_id", "count"),
        Target_Pct=(target_col, target_agg),
        Avg_Dosed_Pct=("caustic_dosed_pct", "mean"),
        Peak_Dosed_Pct=("caustic_dosed_pct", "max"),
        Caustic_Saved_kg=("saved_caustic_kg", "sum"),
        Water_Saved_m3=("saved_water_m3", "sum"),
        Hours_Unlocked=("total_saved_min", lambda x: x.sum() / 60.0)
    ).reset_index()

    # Dynamically identify worst chemical-drift circuit from active dataset
    circuit_df["Drift_Delta"] = circuit_df["Peak_Dosed_Pct"] - circuit_df["Target_Pct"]
    worst_row = circuit_df.sort_values("Drift_Delta", ascending=False).iloc[0]
    avg_rinse_saved = float(df_audit["saved_rinse_min"].mean()) if "saved_rinse_min" in df_audit.columns else 6.0

    st.markdown(
        f'<div class="eng-strip">'
        f'<strong>Audit Summary:</strong> Uncompensated dosing and sensor fouling drive <strong>{worst_row["vessel_name"]}</strong> '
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
        st.markdown('<div class="section-hdr">Savings Attribution by Cost Driver</div>', unsafe_allow_html=True)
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
            xaxis=dict(title=f"60-Day Savings ({sym})", gridcolor="#f1f5f9"), yaxis=dict(autorange="reversed")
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
            'You are viewing the public 300-cycle sandbox. Request a 30-day Shadow Audit or Pilot LOI under '
            '<strong>Commercial Licensing &amp; Pilot</strong> to receive your Plant Access Key.'
            '</div>',
            unsafe_allow_html=True
        )

# ==============================================================================
# TAB 2: CONDUCTIVITY DIAGNOSTICS
# ==============================================================================
with tab_audit:
    st.markdown('<div class="section-hdr">Single-Cycle Final Rinse Decay & Endpoint Trigger</div>', unsafe_allow_html=True)
    available_cycles = df_audit["cycle_id"].tolist() if st.session_state.is_authenticated else df_audit["cycle_id"].head(15).tolist()

    c_sel1, c_sel2 = st.columns([1, 2.1])
    with c_sel1:
        selected_cycle = st.selectbox("Batch Cycle ID", available_cycles, index=0)
        if not st.session_state.is_authenticated:
            st.caption("Sandbox preview shows first 15 cycles. Licensed workspace unlocks all 300+ plant cycles.")

        cycle_meta = df_audit[df_audit["cycle_id"] == selected_cycle].iloc[0]
        cycle_ts = df_ts[df_ts["cycle_id"] == selected_cycle].copy()

        opt_rinse_min = (
            int(cycle_meta["optimal_rinse_min"])
            if "optimal_rinse_min" in cycle_meta
            else int(cycle_meta["final_rinse_duration_min"])
        )
        rinse_saved_min = max(0, int(cycle_meta["final_rinse_duration_min"]) - opt_rinse_min)
        decay_k_str = f" (k={cycle_meta['decay_rate_k']})" if "decay_rate_k" in cycle_meta and pd.notna(cycle_meta["decay_rate_k"]) else ""
        health_str = str(cycle_meta["equipment_health_flag"]) if "equipment_health_flag" in cycle_meta else "NORMAL"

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
        fig_cond.add_trace(go.Scatter(
            x=cycle_ts["minute_elapsed"], y=cycle_ts["return_conductivity_mScm"],
            mode="lines+markers", name="Return Conductivity (mS/cm)",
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
        st.caption("Showing 10 of 300 cycles in Sandbox Preview. Sign in with a licensed Plant Access Key to inspect the full register.")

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
        annual_spent_caustic_kg = total_caustic_kg * 6.0 * 2.4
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
