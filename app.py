import io
import os
import hmac
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cip_shadow_audit import (
    run_full_audit,
    validate_and_normalize_batch_df,
    validate_and_normalize_ts_df,
)

# ---------------------------------------------------------------------------
# Page Configuration & Enterprise Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HydroPulse | Physics-Informed CIP Optimization",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }
        .hp-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            background: linear-gradient(135deg, #0B192C 0%, #102A43 100%);
            color: #F8FAFC;
            padding: 1.25rem 1.6rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
            border: 1px solid #1E3A5F;
        }
        .hp-title {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .hp-subtitle {
            font-size: 0.9rem;
            color: #94A3B8;
            margin-top: 0.25rem;
        }
        .hp-badge {
            background-color: rgba(16, 185, 129, 0.16);
            color: #34D399;
            border: 1px solid rgba(52, 211, 153, 0.4);
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
        }
        .hp-badge-demo {
            background-color: rgba(245, 158, 11, 0.16);
            color: #FBBF24;
            border: 1px solid rgba(251, 191, 36, 0.4);
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
        }
        .kpi-delta {
            font-size: 0.82rem;
            font-weight: 600;
            color: #059669;
            margin-top: 0.35rem;
        }
        .tier-card {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .tier-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.45rem;
        }
        .tier-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0F172A;
        }
        .tier-price {
            font-size: 0.92rem;
            font-weight: 700;
            color: #0284C7;
            font-family: monospace;
        }
        .tier-desc {
            font-size: 0.88rem;
            color: #475569;
            line-height: 1.45;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Multi-Tenant Access Key Validation (Secrets-Backed)
# ---------------------------------------------------------------------------
def validate_access_key(raw_key: str) -> tuple[bool, str]:
    """Validates a client Plant Access Key against st.secrets['client_keys']."""
    cleaned = (raw_key or "").strip()
    if not cleaned:
        return False, ""
    try:
        client_keys = dict(st.secrets.get("client_keys", {}))
    except Exception:
        client_keys = {}

    for valid_key, workspace_label in client_keys.items():
        if hmac.compare_digest(cleaned, str(valid_key).strip()):
            return True, str(workspace_label)
    return False, ""


if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
    st.session_state.workspace_label = ""


# ---------------------------------------------------------------------------
# Default Sample Dataset Loader (Cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_default_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    batch_path = os.path.join(base_dir, "cip_batch_validation.csv")
    ts_path = os.path.join(base_dir, "cip_timeseries_logs.csv")

    if os.path.exists(batch_path) and os.path.exists(ts_path):
        b_df = pd.read_csv(batch_path)
        t_df = pd.read_csv(ts_path)
        return validate_and_normalize_batch_df(b_df), validate_and_normalize_ts_df(t_df)

    # Fallback synthetic single-circuit sample if CSVs are absent
    from generate_cip_data import generate_dataset
    b_df, t_df = generate_dataset(n_cycles=120, seed=42)
    return validate_and_normalize_batch_df(b_df), validate_and_normalize_ts_df(t_df)


# ---------------------------------------------------------------------------
# Sidebar: Workspace Auth, Telemetry Upload & Plant Calibration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🔐 Client Workspace Sign-In")
    if not st.session_state.authenticated:
        key_input = st.text_input(
            "Plant Access Key",
            type="password",
            placeholder="e.g., HP-PHARMA-LAGOS",
            help="Enter your issued HydroPulse Plant Access Key to unlock custom plant CSV uploads and executive report exports.",
        )
        if st.button("Unlock Workspace", use_container_width=True, type="primary"):
            ok, label = validate_access_key(key_input)
            if ok:
                st.session_state.authenticated = True
                st.session_state.workspace_label = label
                st.rerun()
            else:
                st.error("Invalid Plant Access Key. Running in Sandbox Demo Mode.")
        st.caption("Sandbox Demo Mode active — explore with preloaded multi-circuit telemetry.")
    else:
        st.success(f"Authenticated: **{st.session_state.workspace_label}**")
        if st.button("Sign Out", use_container_width=True):
            st.session_state.authenticated = False
            st.session_state.workspace_label = ""
            st.rerun()

    st.divider()
    st.markdown("### 📂 Plant Telemetry Source")

    uploaded_batch = None
    uploaded_ts = None
    if st.session_state.authenticated:
        uploaded_batch = st.file_uploader(
            "Upload Batch Summary CSV",
            type=["csv"],
            help="Required columns: cycle_id, circuit_id, caustic_dose_kg, rinse_water_L, cycle_duration_min (optional: timestamp, atp_rlu, caustic_temp_c, flow_rate_m3h)",
        )
        uploaded_ts = st.file_uploader(
            "Upload Conductivity Time-Series CSV (Optional)",
            type=["csv"],
            help="Columns: cycle_id, time_sec, conductivity_mScm",
        )
    else:
        st.info("Sign in with a Plant Access Key to upload proprietary SCADA/PLC CSV logs.")

    st.divider()
    st.markdown("### ⚙️ Plant Calibration & Economics")

    currency = st.selectbox("Reporting Currency", ["USD ($)", "NGN (₦)"], index=0)
    fx_rate = st.number_input(
        "USD → NGN Exchange Rate",
        min_value=500.0,
        max_value=5000.0,
        value=1550.0,
        step=25.0,
        disabled=(currency == "USD ($)"),
    )

    clean_cutoff_ms = st.slider(
        "Clean Rinse Cutoff (mS/cm)",
        min_value=0.30,
        max_value=2.50,
        value=0.80,
        step=0.05,
        help="Use 0.55–0.65 mS/cm for sterile Pharma PW/WFI loops; 0.80–1.20 mS/cm for Brewery & Dairy.",
    )

    caustic_cost_usd = st.number_input(
        "Caustic Cost (USD / kg 100% NaOH)",
        min_value=0.20,
        max_value=10.00,
        value=1.80,
        step=0.10,
    )
    water_cost_usd = st.number_input(
        "Treated Water + ETP Cost (USD / m³)",
        min_value=0.50,
        max_value=25.00,
        value=3.50,
        step=0.25,
    )
    energy_cost_usd = st.number_input(
        "Thermal Steam / Heating (USD / kWh)",
        min_value=0.02,
        max_value=1.00,
        value=0.12,
        step=0.01,
    )
    downtime_rate_usd = st.number_input(
        "Vessel Opportunity Rate (USD / hr)",
        min_value=0.0,
        max_value=2000.0,
        value=180.0,
        step=10.0,
    )


# ---------------------------------------------------------------------------
# Load & Validate Active Data (In-Memory Tenant Isolation)
# ---------------------------------------------------------------------------
default_batch_df, default_ts_df = load_default_datasets()

if st.session_state.authenticated and uploaded_batch is not None:
    try:
        raw_b = pd.read_csv(io.BytesIO(uploaded_batch.getvalue()))
        batch_df = validate_and_normalize_batch_df(raw_b)
        if uploaded_ts is not None:
            raw_t = pd.read_csv(io.BytesIO(uploaded_ts.getvalue()))
            ts_df = validate_and_normalize_ts_df(raw_t)
        else:
            ts_df = pd.DataFrame(columns=["cycle_id", "time_sec", "conductivity_mScm"])
        data_source_tag = f"Uploaded Plant Dataset ({len(batch_df)} cycles)"
    except Exception as exc:
        st.error(f"CSV Validation Error: {exc}. Reverting to baseline dataset.")
        batch_df, ts_df = default_batch_df, default_ts_df
        data_source_tag = "Baseline Multi-Circuit Telemetry"
else:
    batch_df, ts_df = default_batch_df, default_ts_df
    data_source_tag = "Baseline Multi-Circuit Telemetry"


# ---------------------------------------------------------------------------
# Run 3-Module Physics-Informed ML Audit Engine
# ---------------------------------------------------------------------------
audit_results = run_full_audit(
    batch_df=batch_df,
    ts_df=ts_df,
    clean_cutoff_ms=clean_cutoff_ms,
    caustic_cost_per_kg=caustic_cost_usd,
    water_cost_per_m3=water_cost_usd,
    energy_cost_per_kwh=energy_cost_usd,
    vessel_opportunity_usd_hr=downtime_rate_usd,
)

summary = audit_results["summary"]
enriched_df = audit_results["cycles"]
rinse_fits = audit_results["rinse_fits"]
anomalies_df = audit_results["anomalies"]

# Currency Formatting Helpers
sym = "₦" if currency == "NGN (₦)" else "$"
mult = fx_rate if currency == "NGN (₦)" else 1.0


def fmt_money(usd_val: float, decimals: int = 0) -> str:
    val = usd_val * mult
    if decimals == 0:
        return f"{sym}{val:,.0f}"
    return f"{sym}{val:,.{decimals}f}"


# ---------------------------------------------------------------------------
# Top Header Banner
# ---------------------------------------------------------------------------
if st.session_state.authenticated:
    badge_html = f'<span class="hp-badge">LICENSED WORKSPACE • {st.session_state.workspace_label}</span>'
else:
    badge_html = '<span class="hp-badge-demo">SANDBOX DEMO • PRELOADED PLANT TELEMETRY</span>'

st.markdown(
    f"""
    <div class="hp-header">
        <div>
            <div class="hp-title">💧 HydroPulse PIML — CIP &amp; Rinse Optimization Engine</div>
            <div class="hp-subtitle">
                Physics-Informed Machine Learning (Arrhenius • Reynolds • Exponential Decay • 3σ ATP Guardrail) &nbsp;|&nbsp; {data_source_tag}
            </div>
        </div>
        <div>{badge_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Top KPI Strip (Dynamic Timestamp-Span Annualization)
# ---------------------------------------------------------------------------
obs_days = summary["observed_days"]
n_cycles = summary["total_cycles"]
proj_30d_usd = summary["projected_30d_savings_usd"]
annual_usd = summary["annualized_savings_usd"]
per_cycle_usd = summary["avg_savings_per_cycle_usd"]

chem_kg = summary["total_caustic_saved_kg"]
chem_usd = summary["total_caustic_savings_usd"]
chem_30d_usd = summary["projected_30d_caustic_usd"]

water_l = summary["total_water_saved_l"]
water_usd = summary["total_water_savings_usd"]

time_min = summary["total_time_saved_min"]
energy_kwh = summary["total_energy_saved_kwh"]
qa_pass_pct = summary["atp_safe_compliance_pct"]

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">30-Day Projected Savings ({obs_days:.1f}-Day Observed Window ({n_cycles} cycles))</div>
            <div class="kpi-value">{fmt_money(proj_30d_usd)}</div>
            <div class="kpi-delta">~{fmt_money(annual_usd)} / yr ({fmt_money(per_cycle_usd, 1)}/cycle)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Chemical Saved (Observed Window)</div>
            <div class="kpi-value">{chem_kg:,.1f} kg</div>
            <div class="kpi-delta">{fmt_money(chem_usd)} ({fmt_money(chem_30d_usd)}/mo)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Treated Rinse Water Saved</div>
            <div class="kpi-value">{water_l:,.0f} L</div>
            <div class="kpi-delta">{fmt_money(water_usd)} • {energy_kwh:,.0f} kWh steam saved</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Vessel Time Reclaimed &amp; QA Safety</div>
            <div class="kpi-value">{time_min / 60.0:,.1f} hrs</div>
            <div class="kpi-delta">{qa_pass_pct:.1f}% within 3σ ATP hygiene envelope</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_diagnostics, tab_phase2 = st.tabs(
    [
        "📊 Circuit Overview & TACT Optimization",
        "📈 Conductivity Diagnostics & Anomaly Detection",
        "💼 Commercial Licensing & Pilot",
    ]
)


# ---------------------------------------------------------------------------
# TAB 1: Circuit Overview & TACT Optimization
# ---------------------------------------------------------------------------
with tab_overview:
    col_left, col_right = st.columns([1.35, 1.0])

    with col_left:
        st.subheader("Actual vs. PIML-Optimal Caustic Dosing by Circuit")
        circuit_grp = (
            enriched_df.groupby("circuit_id", as_index=False)
            .agg(
                cycles=("cycle_id", "count"),
                actual_caustic_kg=("caustic_dose_kg", "mean"),
                optimal_caustic_kg=("optimal_caustic_kg", "mean"),
                actual_water_l=("rinse_water_L", "mean"),
                optimal_water_l=("optimal_rinse_L", "mean"),
                avg_savings_usd=("total_savings_usd", "mean"),
            )
        )

        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Bar(
                name="Baseline SCADA Caustic (kg/cycle)",
                x=circuit_grp["circuit_id"],
                y=circuit_grp["actual_caustic_kg"],
                marker_color="#94A3B8",
            )
        )
        fig_bar.add_trace(
            go.Bar(
                name="HydroPulse 3σ-Safe Optimal (kg/cycle)",
                x=circuit_grp["circuit_id"],
                y=circuit_grp["optimal_caustic_kg"],
                marker_color="#0284C7",
            )
        )
        fig_bar.update_layout(
            barmode="group",
            height=360,
            margin=dict(l=15, r=15, t=25, b=25),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            yaxis_title="Caustic Mass (kg NaOH)",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.subheader("Circuit-Level Efficiency Breakdown")
        display_tbl = circuit_grp.copy()
        display_tbl["Savings / Cycle"] = display_tbl["avg_savings_usd"].apply(lambda x: fmt_money(x, 2))
        display_tbl = display_tbl[
            ["circuit_id", "cycles", "actual_caustic_kg", "optimal_caustic_kg", "Savings / Cycle"]
        ].rename(
            columns={
                "circuit_id": "Circuit",
                "cycles": "Cycles",
                "actual_caustic_kg": "Actual NaOH (kg)",
                "optimal_caustic_kg": "Optimal NaOH (kg)",
            }
        )
        st.dataframe(
            display_tbl.style.format({"Actual NaOH (kg)": "{:.2f}", "Optimal NaOH (kg)": "{:.2f}"}),
            use_container_width=True,
            hide_index=True,
            height=340,
        )

    st.subheader("Cycle-by-Cycle Shadow Audit Log")
    preview_cols = [
        "cycle_id",
        "circuit_id",
        "caustic_dose_kg",
        "optimal_caustic_kg",
        "rinse_water_L",
        "optimal_rinse_L",
        "time_saved_min",
        "total_savings_usd",
        "anomaly_flag",
    ]
    available_cols = [c for c in preview_cols if c in enriched_df.columns]
    log_view = enriched_df[available_cols].copy()
    if "total_savings_usd" in log_view.columns:
        log_view["Savings"] = log_view["total_savings_usd"].apply(lambda x: fmt_money(x, 2))
        log_view = log_view.drop(columns=["total_savings_usd"])

    st.dataframe(log_view.head(200), use_container_width=True, hide_index=True)

    # Export Audit CSV
    if st.session_state.authenticated:
        csv_bytes = enriched_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Full PIML Shadow Audit CSV",
            data=csv_bytes,
            file_name=f"hydropulse_shadow_audit_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )
    else:
        st.caption("🔒 Sign in with a Plant Access Key in the sidebar to export the full cycle-level audit CSV.")


# ---------------------------------------------------------------------------
# TAB 2: Conductivity Diagnostics & Anomaly Detection
# ---------------------------------------------------------------------------
with tab_diagnostics:
    st.subheader("Module 1: Exponential Final-Rinse Conductivity Decay ($C(t) = C_0 e^{-kt} + C_{base}$)")

    if not ts_df.empty and "cycle_id" in ts_df.columns:
        cycle_options = sorted(ts_df["cycle_id"].unique().tolist())
        selected_cycle = st.selectbox("Select CIP Cycle to Inspect Conductivity Curve", cycle_options, index=0)
        cyc_ts = ts_df[ts_df["cycle_id"] == selected_cycle].sort_values("time_sec")

        fig_cond = go.Figure()
        fig_cond.add_trace(
            go.Scatter(
                x=cyc_ts["time_sec"],
                y=cyc_ts["conductivity_mScm"],
                mode="lines+markers",
                name="Measured Conductivity (mS/cm)",
                line=dict(color="#0F172A", width=2.5),
            )
        )
        fig_cond.add_hline(
            y=clean_cutoff_ms,
            line_dash="dash",
            line_color="#10B981",
            annotation_text=f"Clean Cutoff ({clean_cutoff_ms:.2f} mS/cm)",
            annotation_position="top right",
        )

        # Highlight tail-flush waste region after crossing cutoff
        below_cutoff = cyc_ts[cyc_ts["conductivity_mScm"] <= clean_cutoff_ms]
        if not below_cutoff.empty:
            t_opt = float(below_cutoff["time_sec"].iloc[0])
            t_end = float(cyc_ts["time_sec"].max())
            if t_end > t_opt:
                fig_cond.add_vrect(
                    x0=t_opt,
                    x1=t_end,
                    fillcolor="rgba(239, 68, 68, 0.12)",
                    layer="below",
                    line_width=0,
                    annotation_text=f"Over-Rinse Tail ({t_end - t_opt:.0f}s wasted)",
                    annotation_position="inside top right",
                )

        fig_cond.update_layout(
            height=370,
            margin=dict(l=15, r=15, t=25, b=25),
            xaxis_title="Final Rinse Elapsed Time (seconds)",
            yaxis_title="Conductivity (mS/cm)",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_cond, use_container_width=True)
    else:
        st.info(
            "No granular second-by-second conductivity time-series uploaded for this batch. "
            "Module 1 estimated rinse savings using batch-level rinse volume & conductivity decay priors."
        )

    st.subheader("Module 3: Mechanical Drift & Fouling Alerts (Spray-Ball / Heat Exchanger MAD Z-Score)")
    if not anomalies_df.empty:
        st.warning(f"{len(anomalies_df)} cycle(s) flagged for mechanical drift (spray-ball shadowing or HX fouling).")
        st.dataframe(anomalies_df, use_container_width=True, hide_index=True)
    else:
        st.success("Zero mechanical drift anomalies detected across the active telemetry window.")


# ---------------------------------------------------------------------------
# TAB 3: Commercial Deployment Tiers & Phase 2 Roadmap
# ---------------------------------------------------------------------------
with tab_phase2:
    st.subheader("Commercial Deployment Tiers (USD ACH/Wire & Localized NGN)")

    p_audit = "₦950,000" if currency == "NGN (₦)" else "$1,500"
    p_saas = "₦1,500,000/mo" if currency == "NGN (₦)" else "$1,950/mo"
    p_skid = "₦65,000,000" if currency == "NGN (₦)" else "$85,000"

    st.markdown(
        f"""
        <div class="tier-card">
            <div class="tier-header">
                <span class="tier-title">Tier 1 — 25-Day Read-Only Shadow Audit</span>
                <span class="tier-price">{p_audit} (Waived for Design-Partner LOIs)</span>
            </div>
            <div class="tier-desc">
                Historical SCADA/PLC CSV audit across up to 6 CIP loops, TACT dosing drift report,
                exponential rinse cutoff model, and 3σ QA ATP swab risk assessment. Credited 100% toward annual SaaS.
            </div>
        </div>

        <div class="tier-card">
            <div class="tier-header">
                <span class="tier-title">Tier 2 — Plant SaaS License (or 25% Shared-Savings)</span>
                <span class="tier-price">{p_saas} per facility</span>
            </div>
            <div class="tier-desc">
                Continuous telemetry, automated endpoint triggers, GMP/QA swab compliance logs, and spray-ball/HX
                drift alerts. Billed via corporate PO / ACH / NGN transfer.
            </div>
        </div>

        <div class="tier-card">
            <div class="tier-header">
                <span class="tier-title">Tier 3 — Phase 2 Polymeric Nanofiltration Skid</span>
                <span class="tier-price">{p_skid} CapEx (or EaaS Lease)</span>
            </div>
            <div class="tier-desc">
                Bolt-on membrane caustic recovery skid for HCUF/CCUF loops—reclaiming active NaOH permeate
                and cutting ETP neutralization acid consumption by ~75%.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Phase 2 Caustic Recovery Simulator (Optional Bolt-On)")
    c1, c2 = st.columns(2)
    with c1:
        recovery_pct = st.slider("Membrane Permeate Recovery Efficiency (%)", 50, 88, 75, 1)
    with c2:
        skid_capex_usd = 85000.0
        annual_chem_usd = summary["annualized_savings_usd"] * 0.65
        reclaimed_yr_usd = annual_chem_usd * (recovery_pct / 100.0)
        payback_yrs = skid_capex_usd / max(reclaimed_yr_usd, 1.0)
        st.metric(
            label="Estimated Additional Caustic Reclaimed / Year",
            value=fmt_money(reclaimed_yr_usd),
            delta=f"Est. CapEx Payback: {payback_yrs:.1f} yrs",
        )
