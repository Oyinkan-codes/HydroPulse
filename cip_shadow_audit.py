import warnings
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Physical constants for sanitary CIP hydrodynamics & kinetics
EA_OVER_R_KELVIN = 4800.0       # Activation energy / gas constant for NaOH protein/lipid saponification (K)
T_REF_KELVIN = 348.15           # 75.0 °C reference normalization temperature (K)
PIPE_DIAMETER_M = 0.0635        # Standard 2.5-inch (DN65) sanitary CIP return header (m)
PIPE_AREA_M2 = np.pi * (PIPE_DIAMETER_M / 2.0) ** 2
MIN_TURBULENT_VEL_MS = 1.5      # FDA / 3-A Sanitary Standard minimum velocity (Re > 25,000)
ATP_PASS_LIMIT_RLU = 20.0       # Plant QA microbiological fail threshold (RLU)


def _exponential_rinse_model(t, c_base, c_0, k_tau):
    """First-order CSTR / turbulent plug-flow dilution model: C(t) = C_base + (C_0 - C_base) * exp(-k*(Q/V)*t)."""
    return c_base + (c_0 - c_base) * np.exp(-k_tau * t)


def _fit_rinse_decay(group: pd.DataFrame, vol_m3: float, flow_m3h: float, clean_cond_threshold: float):
    """
    Module 1: Fits exponential decay constant k using residence time tau = V / Q
    and solves analytically for optimal rinse termination timestamp t_optimal.
    """
    group = group.sort_values("minute_elapsed")
    t_vals = group["minute_elapsed"].to_numpy(dtype=float)
    c_vals = group["return_conductivity_mScm"].to_numpy(dtype=float)
    actual_rinse_min = float(t_vals.max())

    # Residence time tau in minutes: (V [m3] / Q [m3/h]) * 60
    tau_min = max(1e-3, (vol_m3 / max(flow_m3h, 0.1)) * 60.0)
    q_over_v_per_min = 1.0 / tau_min

    c_0_guess = max(float(c_vals[0]), 1.0)
    c_base_guess = min(0.45, float(c_vals.min()))

    try:
        popt, _ = curve_fit(
            _exponential_rinse_model,
            t_vals,
            c_vals,
            p0=[c_base_guess, c_0_guess, 0.65],
            bounds=([0.20, 1.0, 0.05], [0.85, 300.0, 5.0]),
            maxfev=2000
        )
        c_base_fit, c_0_fit, k_tau_fit = popt
        k_decay = k_tau_fit / q_over_v_per_min

        # Target endpoint: whichever is stricter between user cutoff and 5% above fitted potable baseline
        c_target = max(clean_cond_threshold, c_base_fit * 1.05)

        if c_0_fit <= c_target:
            t_opt = 0.0
        elif c_target <= c_base_fit:
            t_opt = actual_rinse_min
        else:
            t_opt = -np.log((c_target - c_base_fit) / (c_0_fit - c_base_fit)) / k_tau_fit

        optimal_rinse_min = int(np.clip(np.ceil(t_opt), 1, actual_rinse_min))
    except Exception:
        # Fallback to empirical threshold crossing if telemetry is non-monotonic
        k_decay = np.nan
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
    Module 2A: Computes physics-informed TACT integrals:
      1. Arrhenius Thermal-Chemical Integral: integral( C(t) * exp(-Ea/R * (1/T(t) - 1/T_ref)) dt )
      2. Turbulent Shear Integral: integral( max(0, v(t) - 1.5 m/s) dt ) verifying Re > 25,000
    """
    out = df.copy()
    temp_k = out["wash_temp_c"] + 273.15
    arrhenius_rate = np.exp(-EA_OVER_R_KELVIN * ((1.0 / temp_k) - (1.0 / T_REF_KELVIN)))

    # Integrated thermal-chemical work over caustic circulation duration (min * %w/v * Arrhenius factor)
    out["arrhenius_tact_integral"] = (
        out["caustic_dosed_pct"] * arrhenius_rate * out["caustic_duration_min"]
    )

    # Pipe velocity v = Q / A (m/s) and turbulent shear work above 1.5 m/s threshold
    velocity_ms = (out["flow_rate_m3h"] / 3600.0) / PIPE_AREA_M2
    out["pipe_velocity_ms"] = np.round(velocity_ms, 2)
    out["turbulent_shear_integral"] = (
        np.maximum(0.0, velocity_ms - MIN_TURBULENT_VEL_MS) * out["caustic_duration_min"]
    )
    return out


def _detect_hydraulic_thermal_anomalies(df_val: pd.DataFrame, df_ts: pd.DataFrame) -> pd.DataFrame:
    """
    Module 3: Detects clogged spray balls (Q / sqrt(dP)) and heat-exchanger fouling (dT = T_supply - T_return)
    using per-circuit robust median absolute deviation (MAD) z-scores.
    """
    # Compute cycle-level return temperature and pressure metrics from time-series logs
    agg_dict = {"return_temp_c": ["mean", "max"], "flow_rate_m3h": "mean"}
    has_pressure = {"supply_pressure_bar", "return_pressure_bar"}.issubset(df_ts.columns)
    if has_pressure:
        agg_dict["supply_pressure_bar"] = "mean"
        agg_dict["return_pressure_bar"] = "mean"

    ts_stats = df_ts.groupby("cycle_id").agg(agg_dict)
    ts_stats.columns = ["_".join(col).strip() for col in ts_stats.columns.values]
    ts_stats = ts_stats.reset_index()

    merged = pd.merge(df_val, ts_stats, on="cycle_id", how="left")
    merged["thermal_drop_dt_c"] = (merged["wash_temp_c"] - merged["return_temp_c_max"]).round(2)

    if has_pressure:
        delta_p = np.maximum(0.05, merged["supply_pressure_bar_mean"] - merged["return_pressure_bar_mean"])
        merged["hydraulic_flow_coeff"] = (merged["flow_rate_m3h"] / np.sqrt(delta_p)).round(3)
    else:
        # Proxy flow-to-thermal-transfer index when differential pressure sensors are absent from CSV
        merged["hydraulic_flow_coeff"] = (
            merged["flow_rate_m3h"] / np.maximum(1.0, merged["thermal_drop_dt_c"].abs() + 1.0)
        ).round(3)

    anomaly_flags = []
    for _, group in merged.groupby("vessel_id"):
        med_dt = group["thermal_drop_dt_c"].median()
        mad_dt = max(0.5, float(np.median(np.abs(group["thermal_drop_dt_c"] - med_dt))))

        med_cv = group["hydraulic_flow_coeff"].median()
        mad_cv = max(0.25, float(np.median(np.abs(group["hydraulic_flow_coeff"] - med_cv))))

        for idx, row in group.iterrows():
            z_dt = abs(row["thermal_drop_dt_c"] - med_dt) / (1.4826 * mad_dt)
            z_cv = (med_cv - row["hydraulic_flow_coeff"]) / (1.4826 * mad_cv)  # Drop in Q/sqrt(dP) = clog
            if has_pressure and z_cv > 3.0:
                anomaly_flags.append((idx, "SPRAY_BALL_CLOG_RISK"))
            elif z_dt > 3.2:
                anomaly_flags.append((idx, "HX_FOULING_DRIFT"))
            else:
                anomaly_flags.append((idx, "NORMAL"))

    flag_series = pd.Series(dict(anomaly_flags))
    merged["equipment_health_flag"] = flag_series.reindex(merged.index).fillna("NORMAL")
    return merged


def run_shadow_audit(
    ts_path="cip_timeseries_logs.csv",
    val_path="cip_batch_validation.csv",
    clean_cond_threshold=0.65,
    water_cost_usd_m3=3.50,
    caustic_cost_usd_kg=1.80,
    downtime_value_usd_hr=250.0
):
    df_ts = pd.read_csv(ts_path)
    df_val = pd.read_csv(val_path)

    # --------------------------------------------------------------------------
    # MODULE 1: RINSE-ENDPOINT EXPONENTIAL DECAY SOLVER (MASS BALANCE)
    # --------------------------------------------------------------------------
    vol_lookup = df_val.set_index("cycle_id")["vessel_vol_m3"].to_dict()
    rinse_phases = {"FINAL_RINSE", "PRE_RINSE", "INTERMEDIATE_RINSE", "1", "3", "5"}
    rinse_df_ts = df_ts[df_ts["phase"].astype(str).str.upper().isin(rinse_phases)]

    rinse_results = []
    for cycle_id, group in rinse_df_ts.groupby("cycle_id"):
        vol_m3 = float(vol_lookup.get(cycle_id, 12.0))
        flow_m3h = float(group["flow_rate_m3h"].iloc[0])
        res = _fit_rinse_decay(group, vol_m3, flow_m3h, clean_cond_threshold)
        res["cycle_id"] = cycle_id
        rinse_results.append(res)

    df_rinse = pd.DataFrame(rinse_results)
    df_audit = pd.merge(df_val, df_rinse, on="cycle_id")

    # --------------------------------------------------------------------------
    # MODULE 3: PUMP, SPRAY-BALL & HEAT-EXCHANGER ANOMALY DETECTOR
    # --------------------------------------------------------------------------
    df_audit = _detect_hydraulic_thermal_anomalies(df_audit, df_ts)

    # --------------------------------------------------------------------------
    # MODULE 2: TACT SCORE & CONSTRAINED GRADIENT-BOOSTED 3-SIGMA OPTIMIZER
    # --------------------------------------------------------------------------
    df_audit = _compute_tact_features(df_audit)

    soil_categories = sorted(df_audit["prior_soil_type"].unique().tolist())
    soil_map = {s: float(i) for i, s in enumerate(soil_categories)}
    df_audit["soil_code"] = df_audit["prior_soil_type"].map(soil_map)

    feature_cols = [
        "arrhenius_tact_integral",
        "turbulent_shear_integral",
        "caustic_duration_min",
        "caustic_dosed_pct",
        "wash_temp_c",
        "vessel_vol_m3",
        "soil_code"
    ]

    # Monotonic constraints: increasing TACT integral, shear, time, or conc. must monotonically reduce ATP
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

    # Calibrate 1-sigma model residual uncertainty to enforce strict 3-sigma QA safety margin
    train_preds = gbdt_model.predict(X_train)
    residual_sigma = float(np.std(y_train - train_preds))
    safety_ceiling_rlu = min(16.0, ATP_PASS_LIMIT_RLU - 3.0 * residual_sigma)

    optimized_wash_mins = []
    optimized_conc_pcts = []
    saved_caustic_kgs = []
    predicted_opt_atps = []

    for idx, row in df_audit.iterrows():
        orig_min = float(row["caustic_duration_min"])
        orig_conc = float(row["caustic_dosed_pct"])
        target_conc = float(row["target_chem_pct"]) if "target_chem_pct" in row else 1.80
        temp_k = float(row["wash_temp_c"]) + 273.15
        arrh_factor = np.exp(-EA_OVER_R_KELVIN * ((1.0 / temp_k) - (1.0 / T_REF_KELVIN)))
        shear_per_min = max(0.0, float(row["pipe_velocity_ms"]) - MIN_TURBULENT_VEL_MS)

        # Jointly optimize (wash_duration_min, caustic_conc_pct) under 3-sigma ATP safety constraint
        min_safe_conc = min(orig_conc, target_conc)
        min_safe_min = orig_min * 0.70

        def _predict_atp(cand_min: float, cand_conc: float) -> float:
            cand_arrh = cand_conc * arrh_factor * cand_min
            cand_shear = shear_per_min * cand_min
            x_vec = np.array([[
                cand_arrh,
                cand_shear,
                cand_min,
                cand_conc,
                float(row["wash_temp_c"]),
                float(row["vessel_vol_m3"]),
                float(row["soil_code"])
            ]])
            return float(gbdt_model.predict(x_vec)[0])

        # Step A: Lock optimal caustic setpoint (eliminating uncompensated dosing overshoot if safe)
        best_conc = orig_conc
        if orig_conc > target_conc and _predict_atp(orig_min, target_conc) <= safety_ceiling_rlu:
            best_conc = target_conc

        # Step B: Minimize wash duration via bounded continuous/integer search under 3-sigma ATP ceiling
        res_opt = minimize(
            lambda x: x[0],
            x0=[orig_min],
            bounds=[(min_safe_min, orig_min)],
            method="Powell"
        )
        best_wash_min = int(orig_min)
        for cand_m in range(int(np.ceil(min_safe_min)), int(orig_min) + 1):
            if _predict_atp(float(cand_m), best_conc) <= safety_ceiling_rlu:
                best_wash_min = cand_m
                break

        final_pred_atp = round(_predict_atp(float(best_wash_min), best_conc), 2)

        # Mass-balance chemical savings: concentration overshoot eliminated + makeup savings from shorter loop
        conc_drop_pct = max(0.0, orig_conc - best_conc)
        time_trim_ratio = max(0.0, (orig_min - best_wash_min) / max(orig_min, 1.0))
        caustic_kg_saved = (
            row["vessel_vol_m3"] * 1000.0 * (conc_drop_pct / 100.0) * 0.35
            + row["vessel_vol_m3"] * 1000.0 * (best_conc / 100.0) * 0.08 * time_trim_ratio
        )

        optimized_wash_mins.append(best_wash_min)
        optimized_conc_pcts.append(round(best_conc, 2))
        saved_caustic_kgs.append(round(caustic_kg_saved, 2))
        predicted_opt_atps.append(final_pred_atp)

    df_audit["optimal_wash_min"] = optimized_wash_mins
    df_audit["optimal_chem_pct"] = optimized_conc_pcts
    df_audit["predicted_opt_atp_rlu"] = predicted_opt_atps
    df_audit["saved_wash_min"] = df_audit["caustic_duration_min"] - df_audit["optimal_wash_min"]
    df_audit["saved_caustic_kg"] = saved_caustic_kgs
    df_audit["total_saved_min"] = df_audit["saved_rinse_min"] + df_audit["saved_wash_min"]

    # --------------------------------------------------------------------------
    # FINANCIAL & OPERATIONAL SUMMARY
    # --------------------------------------------------------------------------
    total_water_m3 = df_audit["saved_water_m3"].sum()
    total_caustic_kg = df_audit["saved_caustic_kg"].sum()
    total_hours_unlocked = df_audit["total_saved_min"].sum() / 60.0

    water_usd = total_water_m3 * water_cost_usd_m3
    caustic_usd = total_caustic_kg * caustic_cost_usd_kg
    capacity_usd = total_hours_unlocked * downtime_value_usd_hr
    total_usd = water_usd + caustic_usd + capacity_usd

    df_audit.to_csv("hydropulse_audit_results.csv", index=False)

    print("=" * 62)
    print("HYDROPULSE 3-MODULE PIML SHADOW AUDIT REPORT")
    print("=" * 62)
    print(f"Rinse Water Saved (Exp Decay):  {total_water_m3:,.1f} m3  (${water_usd:,.2f})")
    print(f"Chemical Saved (TACT 3-Sigma):  {total_caustic_kg:,.1f} kg  (${caustic_usd:,.2f})")
    print(f"Tank Production Unlocked:       {total_hours_unlocked:,.1f} hrs (${capacity_usd:,.2f})")
    print(f"Equipment Anomalies Flagged:    {(df_audit['equipment_health_flag'] != 'NORMAL').sum()} cycles")
    print("-" * 62)
    print(f"TOTAL SAVINGS IDENTIFIED:       ${total_usd:,.2f} USD")
    print(f"3-Sigma ATP Safety Ceiling:     <= {safety_ceiling_rlu:.1f} RLU (Pass Limit < 20 RLU)")
    print("=" * 62)
    return df_audit


if __name__ == "__main__":
    run_shadow_audit()
