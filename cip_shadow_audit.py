import warnings
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Physical constants for sanitary CIP hydrodynamics & kinetics
EA_OVER_R_KELVIN = 4800.0       # Activation energy / R for NaOH protein/lipid saponification (K)
T_REF_KELVIN = 348.15           # 75.0 °C reference normalization temperature (K)
PIPE_DIAMETER_M = 0.0635        # Standard 2.5-inch (DN65) sanitary CIP return header (m)
PIPE_AREA_M2 = np.pi * (PIPE_DIAMETER_M / 2.0) ** 2
MIN_TURBULENT_VEL_MS = 1.5      # FDA / 3-A Sanitary Standard minimum velocity (Re > 25,000)
ATP_PASS_LIMIT_RLU = 20.0       # Plant QA microbiological fail threshold (RLU)
MIN_ML_TRAINING_CYCLES = 30     # Minimum batch count before enabling GBDT residual learning
MIN_MAD_BASELINE_CYCLES = 5     # Minimum cycles per circuit for statistical MAD z-score baseline

SOIL_DIFFICULTY_MAP = {
    "light_filtrate_bbt": 0.65,
    "light": 0.65,
    "standard_wort_brewhouse": 1.00,
    "standard": 1.00,
    "heavy_yeast_trub_fv": 1.45,
    "heavy": 1.45,
}


def compute_span_metrics(df: pd.DataFrame, default_cycles_per_day: float = 4.0) -> dict:
    """
    Dynamically calculates elapsed calendar span from timestamps.
    Handles 1-CIP samples, 1-2 day logs, and 365+ day multi-site logs without division-by-zero.
    """
    n_cycles = max(1, len(df))
    if "timestamp" in df.columns and df["timestamp"].notna().sum() >= 2:
        ts = pd.to_datetime(df["timestamp"], errors="coerce").dropna()
        if len(ts) >= 2:
            raw_days = (ts.max() - ts.min()).total_seconds() / 86400.0
            if raw_days >= 0.25:
                # Add average inter-cycle interval so inclusive window matches true operating duration
                avg_gap_days = raw_days / max(1, len(ts) - 1)
                effective_days = max(1.0, raw_days + avg_gap_days)
                cycles_per_day = n_cycles / effective_days
                return {
                    "n_cycles": n_cycles,
                    "span_days": round(effective_days, 2),
                    "cycles_per_day": round(cycles_per_day, 2),
                    "is_extrapolated_cadence": False,
                    "window_label": f"{effective_days:.1f}-Day Observed Window ({n_cycles} cycles)"
                }

    # Fallback for 1-CIP sample or timestamp-less CSVs: scale cleanly using plant cadence (default 4 CIPs/day)
    inferred_days = max(0.25, n_cycles / default_cycles_per_day)
    return {
        "n_cycles": n_cycles,
        "span_days": round(inferred_days, 2),
        "cycles_per_day": default_cycles_per_day,
        "is_extrapolated_cadence": True,
        "window_label": f"{n_cycles}-Cycle Sample (Scaled @ {default_cycles_per_day:.0f} CIPs/day)"
    }


def _exponential_rinse_model(t, c_base, c_0, k_tau):
    """First-order CSTR / turbulent plug-flow dilution model: C(t) = C_base + (C_0 - C_base) * exp(-k*(Q/V)*t)."""
    return c_base + (c_0 - c_base) * np.exp(-k_tau * t)


def _fit_rinse_decay(group: pd.DataFrame, vol_m3: float, flow_m3h: float, clean_cond_threshold: float) -> dict:
    """
    Module 1: Fits exponential decay constant k using residence time tau = V / Q
    and solves analytically for optimal rinse termination timestamp t_optimal.
    Includes full guardrails for short or flat 1-CIP sample traces.
    """
    group = group.sort_values("minute_elapsed")
    t_vals = group["minute_elapsed"].to_numpy(dtype=float)
    c_vals = group["return_conductivity_mScm"].to_numpy(dtype=float)

    if len(t_vals) == 0:
        return {
            "actual_rinse_min": 0,
            "optimal_rinse_min": 0,
            "saved_rinse_min": 0,
            "saved_water_m3": 0.0,
            "decay_rate_k": np.nan,
            "residence_time_min": round((vol_m3 / max(flow_m3h, 0.1)) * 60.0, 2)
        }

    actual_rinse_min = float(t_vals.max())
    tau_min = max(1e-3, (vol_m3 / max(flow_m3h, 0.1)) * 60.0)
    q_over_v_per_min = 1.0 / tau_min

    c_0_guess = max(float(c_vals[0]), 1.0)
    c_base_guess = min(0.45, float(c_vals.min()))
    k_decay = np.nan
    optimal_rinse_min = None

    # Require at least 4 distinct time points and measurable decay before running nonlinear curve_fit
    if len(t_vals) >= 4 and (c_vals.max() - c_vals.min()) > 0.5:
        try:
            popt, _ = curve_fit(
                _exponential_rinse_model,
                t_vals,
                c_vals,
                p0=[c_base_guess, c_0_guess, 0.65],
                bounds=([0.20, 1.0, 0.05], [0.85, 300.0, 5.0]),
                maxfev=1500
            )
            c_base_fit, c_0_fit, k_tau_fit = popt
            k_decay = k_tau_fit / q_over_v_per_min

            c_target = max(clean_cond_threshold, c_base_fit * 1.05)
            if c_0_fit <= c_target:
                t_opt = 1.0
            elif c_target <= c_base_fit:
                t_opt = actual_rinse_min
            else:
                t_opt = -np.log((c_target - c_base_fit) / (c_0_fit - c_base_fit)) / k_tau_fit

            optimal_rinse_min = int(np.clip(np.ceil(t_opt), 1, max(1, int(actual_rinse_min))))
        except Exception:
            optimal_rinse_min = None

    if optimal_rinse_min is None:
        clean_mins = group[group["return_conductivity_mScm"] <= clean_cond_threshold]["minute_elapsed"]
        optimal_rinse_min = int(clean_mins.min()) if len(clean_mins) > 0 else int(actual_rinse_min)

    saved_rinse_min = max(0, int(actual_rinse_min) - optimal_rinse_min)
    saved_water_m3 = (saved_rinse_min / 60.0) * flow_m3h

    return {
        "actual_rinse_min": int(actual_rinse_min),
        "optimal_rinse_min": optimal_rinse_min,
        "saved_rinse_min": saved_rinse_min,
        "saved_water_m3": round(saved_water_m3, 3),
        "decay_rate_k": round(float(k_decay), 4) if not np.isnan(k_decay) else np.nan,
        "residence_time_min": round(tau_min, 2)
    }


def _compute_tact_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Module 2A: Vectorized computation of physics-informed TACT integrals:
      1. Arrhenius Thermal-Chemical Integral
      2. Turbulent Shear Integral (verifying Re > 25,000 / v > 1.5 m/s)
      3. Analytical Soil-Normalized TACT Index (for 1-CIP & small-sample physics fallback)
    """
    out = df.copy()
    temp_c = out["wash_temp_c"].to_numpy(dtype=float)
    conc_pct = out["caustic_dosed_pct"].to_numpy(dtype=float)
    dur_min = out["caustic_duration_min"].to_numpy(dtype=float)
    flow_m3h = out["flow_rate_m3h"].to_numpy(dtype=float)

    temp_k = temp_c + 273.15
    arrhenius_rate = np.exp(-EA_OVER_R_KELVIN * ((1.0 / temp_k) - (1.0 / T_REF_KELVIN)))
    out["arrhenius_rate"] = arrhenius_rate
    out["arrhenius_tact_integral"] = conc_pct * arrhenius_rate * dur_min

    velocity_ms = (flow_m3h / 3600.0) / PIPE_AREA_M2
    out["pipe_velocity_ms"] = np.round(velocity_ms, 2)
    out["turbulent_shear_integral"] = np.maximum(0.0, velocity_ms - MIN_TURBULENT_VEL_MS) * dur_min

    soil_raw = out["prior_soil_type"].astype(str).str.lower().str.strip() if "prior_soil_type" in out.columns else pd.Series(["standard"] * len(out))
    soil_factors = soil_raw.map(SOIL_DIFFICULTY_MAP).fillna(1.0).to_numpy(dtype=float)
    out["soil_factor"] = soil_factors

    # Dimensionless physical cleaning work normalized to soil load
    temp_factor = np.where(temp_c >= 55.0, temp_c / 75.0, 0.72)
    out["physics_tact_score"] = (dur_min * conc_pct * temp_factor) / soil_factors
    return out


def _detect_hydraulic_thermal_anomalies(df_val: pd.DataFrame, df_ts: pd.DataFrame) -> pd.DataFrame:
    """
    Module 3: Detects clogged spray balls (Q / sqrt(dP)) and heat-exchanger fouling (dT = T_supply - T_return).
    Uses per-circuit MAD z-scores when n >= 5 cycles exist, and physical safety bounds when n < 5.
    """
    if df_ts.empty or "cycle_id" not in df_ts.columns:
        out = df_val.copy()
        out["thermal_drop_dt_c"] = 0.0
        out["hydraulic_flow_coeff"] = out["flow_rate_m3h"]
        out["equipment_health_flag"] = "NORMAL"
        return out

    agg_dict = {"flow_rate_m3h": "mean"}
    if "return_temp_c" in df_ts.columns:
        agg_dict["return_temp_c"] = ["mean", "max"]
    has_pressure = {"supply_pressure_bar", "return_pressure_bar"}.issubset(df_ts.columns)
    if has_pressure:
        agg_dict["supply_pressure_bar"] = "mean"
        agg_dict["return_pressure_bar"] = "mean"

    ts_stats = df_ts.groupby("cycle_id").agg(agg_dict)
    ts_stats.columns = ["_".join(col).strip() if isinstance(col, tuple) else str(col) for col in ts_stats.columns.values]
    ts_stats = ts_stats.reset_index()

    merged = pd.merge(df_val, ts_stats, on="cycle_id", how="left")
    ret_temp_col = "return_temp_c_max" if "return_temp_c_max" in merged.columns else "wash_temp_c"
    merged["thermal_drop_dt_c"] = (merged["wash_temp_c"] - merged[ret_temp_col].fillna(merged["wash_temp_c"])).round(2)

    if has_pressure:
        delta_p = np.maximum(0.05, merged["supply_pressure_bar_mean"] - merged["return_pressure_bar_mean"])
        merged["hydraulic_flow_coeff"] = (merged["flow_rate_m3h"] / np.sqrt(delta_p)).round(3)
    else:
        merged["hydraulic_flow_coeff"] = (
            merged["flow_rate_m3h"] / np.maximum(1.0, merged["thermal_drop_dt_c"].abs() + 1.0)
        ).round(3)

    anomaly_flags = {}
    group_col = "vessel_id" if "vessel_id" in merged.columns else "vessel_name"

    for _, group in merged.groupby(group_col):
        if len(group) >= MIN_MAD_BASELINE_CYCLES:
            med_dt = float(group["thermal_drop_dt_c"].median())
            mad_dt = max(0.5, float(np.median(np.abs(group["thermal_drop_dt_c"] - med_dt))))

            med_cv = float(group["hydraulic_flow_coeff"].median())
            mad_cv = max(0.25, float(np.median(np.abs(group["hydraulic_flow_coeff"] - med_cv))))

            for idx, row in group.iterrows():
                z_dt = abs(float(row["thermal_drop_dt_c"]) - med_dt) / (1.4826 * mad_dt)
                z_cv = (med_cv - float(row["hydraulic_flow_coeff"])) / (1.4826 * mad_cv)
                if has_pressure and z_cv > 3.0:
                    anomaly_flags[idx] = "SPRAY_BALL_CLOG_RISK"
                elif z_dt > 3.2:
                    anomaly_flags[idx] = "HX_FOULING_DRIFT"
                else:
                    anomaly_flags[idx] = "NORMAL"
        else:
            # Small-sample physical threshold fallback (works for 1-CIP sample without MAD zero-division)
            for idx, row in group.iterrows():
                if has_pressure and float(row["hydraulic_flow_coeff"]) < 8.5:
                    anomaly_flags[idx] = "SPRAY_BALL_CLOG_RISK"
                elif abs(float(row["thermal_drop_dt_c"])) > 18.0:
                    anomaly_flags[idx] = "HX_FOULING_DRIFT"
                else:
                    anomaly_flags[idx] = "NORMAL"

    merged["equipment_health_flag"] = pd.Series(anomaly_flags).reindex(merged.index).fillna("NORMAL")
    return merged


def _ensure_required_columns(df_val: pd.DataFrame, df_ts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalizes missing optional columns so minimal 1-CIP CSVs never fail KeyError checks."""
    val = df_val.copy()
    ts = df_ts.copy()

    if "cycle_id" not in val.columns:
        val["cycle_id"] = [f"CIP-{i+1:04d}" for i in range(len(val))]
    if "vessel_id" not in val.columns:
        val["vessel_id"] = val["vessel_name"] if "vessel_name" in val.columns else "CIP-LOOP-01"
    if "vessel_name" not in val.columns:
        val["vessel_name"] = val["vessel_id"]
    if "vessel_vol_m3" not in val.columns:
        val["vessel_vol_m3"] = 12.0
    if "flow_rate_m3h" not in val.columns:
        val["flow_rate_m3h"] = 18.0
    if "prior_soil_type" not in val.columns:
        val["prior_soil_type"] = "Standard_Wort_Brewhouse"
    if "target_chem_pct" not in val.columns:
        val["target_chem_pct"] = 1.80
    if "caustic_dosed_pct" not in val.columns:
        val["caustic_dosed_pct"] = val["target_chem_pct"]
    if "wash_temp_c" not in val.columns:
        val["wash_temp_c"] = 78.0
    if "caustic_duration_min" not in val.columns:
        val["caustic_duration_min"] = 25
    if "atp_swab_rlu" not in val.columns:
        val["atp_swab_rlu"] = 8
    if "swab_result" not in val.columns:
        val["swab_result"] = np.where(val["atp_swab_rlu"] < 20, "PASS", "FAIL")

    # Synthesize minimal rinse curve from validation row if time-series log is empty
    if ts.empty:
        synth_rows = []
        for _, r in val.iterrows():
            r_min = int(r["final_rinse_duration_min"]) if "final_rinse_duration_min" in r and pd.notna(r["final_rinse_duration_min"]) else 16
            c0 = float(r["caustic_dosed_pct"]) * 38.0
            for m in range(r_min + 1):
                cond = round(max(0.45, 0.45 + (c0 - 0.45) * np.exp(-0.68 * m)), 3)
                synth_rows.append({
                    "cycle_id": r["cycle_id"],
                    "vessel_id": r["vessel_id"],
                    "phase": "FINAL_RINSE",
                    "minute_elapsed": m,
                    "return_conductivity_mScm": cond,
                    "return_temp_c": round(max(26.0, float(r["wash_temp_c"]) - m * 2.8), 1),
                    "flow_rate_m3h": float(r["flow_rate_m3h"])
                })
        ts = pd.DataFrame(synth_rows)

    if "final_rinse_duration_min" not in val.columns:
        max_mins = ts.groupby("cycle_id")["minute_elapsed"].max().to_dict()
        val["final_rinse_duration_min"] = val["cycle_id"].map(max_mins).fillna(16).astype(int)

    return val, ts


def run_shadow_audit(
    ts_path="cip_timeseries_logs.csv",
    val_path="cip_batch_validation.csv",
    df_ts_override: pd.DataFrame | None = None,
    df_val_override: pd.DataFrame | None = None,
    clean_cond_threshold: float = 0.65,
    water_cost_usd_m3: float = 3.50,
    caustic_cost_usd_kg: float = 1.80,
    downtime_value_usd_hr: float = 250.0,
    write_csv: bool = False
) -> pd.DataFrame:
    """
    Runs the 3-Module PIML CIP Shadow Audit in memory.
    Works seamlessly for 1-CIP sample rows, 1-2 day logs, and 365-day multi-site historians.
    """
    raw_ts = df_ts_override.copy() if df_ts_override is not None else pd.read_csv(ts_path)
    raw_val = df_val_override.copy() if df_val_override is not None else pd.read_csv(val_path)

    df_val, df_ts = _ensure_required_columns(raw_val, raw_ts)

    # --------------------------------------------------------------------------
    # MODULE 1: RINSE-ENDPOINT EXPONENTIAL DECAY SOLVER (MASS BALANCE)
    # --------------------------------------------------------------------------
    vol_lookup = df_val.set_index("cycle_id")["vessel_vol_m3"].to_dict()
    flow_lookup = df_val.set_index("cycle_id")["flow_rate_m3h"].to_dict()
    rinse_phases = {"FINAL_RINSE", "PRE_RINSE", "INTERMEDIATE_RINSE", "1", "3", "5"}

    if "phase" in df_ts.columns:
        rinse_df_ts = df_ts[df_ts["phase"].astype(str).str.upper().isin(rinse_phases)]
        if rinse_df_ts.empty:
            rinse_df_ts = df_ts
    else:
        rinse_df_ts = df_ts

    rinse_groups = {cid: grp for cid, grp in rinse_df_ts.groupby("cycle_id")}
    rinse_results = []
    for _, row in df_val.iterrows():
        cid = row["cycle_id"]
        vol_m3 = float(vol_lookup.get(cid, 12.0))
        flow_m3h = float(flow_lookup.get(cid, 18.0))
        if cid in rinse_groups:
            res = _fit_rinse_decay(rinse_groups[cid], vol_m3, flow_m3h, clean_cond_threshold)
        else:
            act_min = int(row["final_rinse_duration_min"])
            res = {
                "actual_rinse_min": act_min,
                "optimal_rinse_min": act_min,
                "saved_rinse_min": 0,
                "saved_water_m3": 0.0,
                "decay_rate_k": np.nan,
                "residence_time_min": round((vol_m3 / max(flow_m3h, 0.1)) * 60.0, 2)
            }
        res["cycle_id"] = cid
        rinse_results.append(res)

    df_rinse = pd.DataFrame(rinse_results)
    df_audit = pd.merge(df_val, df_rinse, on="cycle_id", how="left")

    # --------------------------------------------------------------------------
    # MODULE 3: PUMP, SPRAY-BALL & HEAT-EXCHANGER ANOMALY DETECTOR
    # --------------------------------------------------------------------------
    df_audit = _detect_hydraulic_thermal_anomalies(df_audit, df_ts)

    # --------------------------------------------------------------------------
    # MODULE 2: HYBRID TACT PHYSICS + CONSTRAINED GBDT 3-SIGMA OPTIMIZER
    # --------------------------------------------------------------------------
    df_audit = _compute_tact_features(df_audit)

    # Analytical physics ATP predictor (calibrated to TACT work: ATP_expected = 27 - 0.42 * TACT)
    # Used both as a physical floor and as the primary engine when n < 30 cycles (e.g. 1-CIP sample)
    def _physics_atp_predict(tact_val: np.ndarray) -> np.ndarray:
        return np.clip(27.0 - (0.42 * tact_val), 2.0, 60.0)

    use_ml_hybrid = len(df_audit) >= MIN_ML_TRAINING_CYCLES and df_audit["atp_swab_rlu"].nunique() >= 3

    if use_ml_hybrid:
        soil_categories = sorted(df_audit["prior_soil_type"].astype(str).unique().tolist())
        soil_map = {s: float(i) for i, s in enumerate(soil_categories)}
        df_audit["soil_code"] = df_audit["prior_soil_type"].astype(str).map(soil_map).fillna(0.0)

        feature_cols = [
            "arrhenius_tact_integral",
            "turbulent_shear_integral",
            "caustic_duration_min",
            "caustic_dosed_pct",
            "wash_temp_c",
            "vessel_vol_m3",
            "soil_code"
        ]
        monotonic_cst = [-1, -1, -1, -1, -1, 0, 1]

        gbdt_model = HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.06,
            max_depth=4,
            monotonic_cst=monotonic_cst,
            random_state=42
        )
        X_train = df_audit[feature_cols].to_numpy(dtype=float)
        y_train = df_audit["atp_swab_rlu"].to_numpy(dtype=float)
        gbdt_model.fit(X_train, y_train)

        train_preds = gbdt_model.predict(X_train)
        residual_sigma = float(np.std(y_train - train_preds))
        safety_ceiling_rlu = float(np.clip(ATP_PASS_LIMIT_RLU - 3.0 * residual_sigma, 12.0, 16.0))
        engine_mode = "HYBRID_PIML_GBDT_3SIGMA"
    else:
        safety_ceiling_rlu = 15.0  # Conservative physical safety buffer for small/1-CIP datasets
        engine_mode = "ANALYTICAL_TACT_PHYSICS_FALLBACK"

    # Vectorized candidate optimization across all cycles (fast for 1 cycle or 50,000 cycles)
    n_rows = len(df_audit)
    orig_mins = df_audit["caustic_duration_min"].to_numpy(dtype=float)
    orig_concs = df_audit["caustic_dosed_pct"].to_numpy(dtype=float)
    target_concs = df_audit["target_chem_pct"].to_numpy(dtype=float)
    wash_temps = df_audit["wash_temp_c"].to_numpy(dtype=float)
    vessel_vols = df_audit["vessel_vol_m3"].to_numpy(dtype=float)
    soil_factors = df_audit["soil_factor"].to_numpy(dtype=float)
    arrh_rates = df_audit["arrhenius_rate"].to_numpy(dtype=float)
    pipe_vels = df_audit["pipe_velocity_ms"].to_numpy(dtype=float)
    soil_codes = df_audit["soil_code"].to_numpy(dtype=float) if "soil_code" in df_audit.columns else np.zeros(n_rows)

    temp_factors = np.where(wash_temps >= 55.0, wash_temps / 75.0, 0.72)
    shear_per_mins = np.maximum(0.0, pipe_vels - MIN_TURBULENT_VEL_MS)

    def _eval_batch_atp(cand_mins: np.ndarray, cand_concs: np.ndarray) -> np.ndarray:
        cand_tact_score = (cand_mins * cand_concs * temp_factors) / soil_factors
        phys_pred = _physics_atp_predict(cand_tact_score)
        if not use_ml_hybrid:
            return phys_pred
        cand_arrh = cand_concs * arrh_rates * cand_mins
        cand_shear = shear_per_mins * cand_mins
        X_cand = np.column_stack([
            cand_arrh, cand_shear, cand_mins, cand_concs, wash_temps, vessel_vols, soil_codes
        ])
        ml_pred = gbdt_model.predict(X_cand)
        # Conservative envelope: take stricter (higher predicted RLU) of ML and analytical physics
        return np.maximum(ml_pred, phys_pred)

    # Step A: Eliminate uncompensated dosing overshoot down to circuit target_chem_pct if safe
    cand_target_concs = np.minimum(orig_concs, target_concs)
    atp_at_target_conc = _eval_batch_atp(orig_mins, cand_target_concs)
    best_concs = np.where((orig_concs > target_concs) & (atp_at_target_conc <= safety_ceiling_rlu), cand_target_concs, orig_concs)

    # Step B: Vectorized grid search over wash duration trim ratios (70% to 100% of original wash time)
    best_wash_mins = np.ceil(orig_mins).astype(int)
    for trim_ratio in np.linspace(0.70, 0.98, 15):
        cand_mins = np.ceil(orig_mins * trim_ratio)
        cand_atp = _eval_batch_atp(cand_mins, best_concs)
        can_trim = (cand_mins < best_wash_mins) & (cand_atp <= safety_ceiling_rlu)
        best_wash_mins = np.where(can_trim, cand_mins.astype(int), best_wash_mins)

    final_pred_atps = np.round(_eval_batch_atp(best_wash_mins.astype(float), best_concs), 2)

    conc_drop_pcts = np.maximum(0.0, orig_concs - best_concs)
    time_trim_ratios = np.maximum(0.0, (orig_mins - best_wash_mins) / np.maximum(orig_mins, 1.0))
    saved_caustic_kgs = np.round(
        vessel_vols * 1000.0 * (conc_drop_pcts / 100.0) * 0.35
        + vessel_vols * 1000.0 * (best_concs / 100.0) * 0.08 * time_trim_ratios,
        2
    )

    df_audit["optimal_wash_min"] = best_wash_mins
    df_audit["optimal_chem_pct"] = np.round(best_concs, 2)
    df_audit["predicted_opt_atp_rlu"] = final_pred_atps
    df_audit["saved_wash_min"] = np.maximum(0, df_audit["caustic_duration_min"].astype(int) - df_audit["optimal_wash_min"])
    df_audit["saved_caustic_kg"] = saved_caustic_kgs
    df_audit["total_saved_min"] = df_audit["saved_rinse_min"] + df_audit["saved_wash_min"]
    df_audit["piml_engine_mode"] = engine_mode

    if write_csv:
        df_audit.to_csv("hydropulse_audit_results.csv", index=False)

    return df_audit


if __name__ == "__main__":
    res = run_shadow_audit(write_csv=True)
    span = compute_span_metrics(res)
    tot_usd = (
        res["saved_water_m3"].sum() * 3.50
        + res["saved_caustic_kg"].sum() * 1.80
        + (res["total_saved_min"].sum() / 60.0) * 250.0
    )
    annual_usd = (tot_usd / span["span_days"]) * 365.0
    print("=" * 64)
    print(f"HYDROPULSE 3-MODULE PIML AUDIT ({span['window_label']})")
    print("=" * 64)
    print(f"Engine Mode:                {res['piml_engine_mode'].iloc[0]}")
    print(f"Window Savings Found:       ${tot_usd:,.2f} USD")
    print(f"Annualized Run-Rate (365d): ${annual_usd:,.2f} USD / yr")
    print("=" * 64)
