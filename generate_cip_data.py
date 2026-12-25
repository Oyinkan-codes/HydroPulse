import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)


def generate_factory_cip_logs(num_cycles=300):
    # Calibrated to Real Diversey / Guinness Nigeria Brewery CIP Validation Regimes
    # Includes both global sanitary labels and Diversey circuit codes (HCF, HCUF, CCF, CCUF, AF, AUF)
    circuits = [
        {"id": "HCF-01",  "name": "Hot Caustic Supply (HCF - Brewhouse)",      "vol_m3": 15.0, "flow_m3h": 22.0, "target_pct": 1.80, "drift_max": 2.35},
        {"id": "HCUF-01", "name": "Hot Caustic Return (HCUF - Fermenters)",     "vol_m3": 18.0, "flow_m3h": 24.0, "target_pct": 1.98, "drift_max": 3.84},
        {"id": "CCF-02",  "name": "Cold Caustic Supply (CCF - Bright Beer)",    "vol_m3": 12.0, "flow_m3h": 18.0, "target_pct": 2.10, "drift_max": 2.50},
        {"id": "CCUF-02", "name": "Cold Caustic Return (CCUF - Filtration)",    "vol_m3": 12.0, "flow_m3h": 18.0, "target_pct": 1.76, "drift_max": 2.12},
        {"id": "AF-03",   "name": "Acid Supply Loop (AF - Scale Passivation)",  "vol_m3": 8.0,  "flow_m3h": 15.0, "target_pct": 1.84, "drift_max": 2.00},
        {"id": "AUF-03",  "name": "Acid Return Loop (AUF - Conditioning)",      "vol_m3": 8.0,  "flow_m3h": 15.0, "target_pct": 1.64, "drift_max": 1.68},
    ]

    soils = [
        {"type": "Light_Filtrate_BBT", "soil_factor": 0.65},
        {"type": "Standard_Wort_Brewhouse", "soil_factor": 1.00},
        {"type": "Heavy_Yeast_Trub_FV", "soil_factor": 1.45},
    ]

    timeseries_rows = []
    validation_rows = []
    start_time = datetime(2026, 9, 1, 6, 0, 0)

    for c in range(1, num_cycles + 1):
        cycle_id = f"CIP-{c:04d}"
        circuit = circuits[np.random.randint(0, len(circuits))]
        soil = soils[np.random.randint(0, len(soils))]
        cycle_start = start_time + timedelta(hours=c * 5.0)

        # Rigid factory timer settings
        caustic_wash_min = np.random.choice([20, 25, 30])
        final_rinse_min = np.random.choice([14, 16, 20])

        # Realistic chemical concentration drift (e.g., HCUF drifting from 1.98% up to 3.84%)
        actual_chem_pct = round(np.random.uniform(circuit["target_pct"], circuit["drift_max"]), 2)
        is_hot = circuit["id"].startswith("H")
        wash_temp_c = round(np.random.uniform(76.0, 83.0), 1) if is_hot else round(np.random.uniform(25.0, 35.0), 1)

        # Simulate occasional spray-ball clogging (~3.5% of cycles) causing elevated supply backpressure
        is_spray_ball_fouled = (np.random.rand() < 0.035)
        base_supply_bar = 3.2 if is_hot else 2.8
        supply_pressure_bar = round(base_supply_bar + (1.35 if is_spray_ball_fouled else np.random.normal(0, 0.08)), 2)
        return_pressure_bar = round(1.15 + np.random.normal(0, 0.05), 2)

        # Physics-based TACT score
        temp_factor = (wash_temp_c / 75.0) if is_hot else 0.72
        tact_score = (caustic_wash_min * actual_chem_pct * temp_factor) / soil["soil_factor"]
        atp_rlu = max(2, int(np.random.normal(27 - (tact_score * 0.42), 2.8)))
        swab_status = "PASS" if atp_rlu < 20 else "FAIL"

        validation_rows.append({
            "cycle_id": cycle_id,
            "timestamp": cycle_start.strftime("%Y-%m-%d %H:%M:%S"),
            "vessel_id": circuit["id"],
            "vessel_name": circuit["name"],
            "vessel_vol_m3": circuit["vol_m3"],
            "flow_rate_m3h": circuit["flow_m3h"],
            "prior_soil_type": soil["type"],
            "target_chem_pct": circuit["target_pct"],
            "caustic_dosed_pct": actual_chem_pct,
            "wash_temp_c": wash_temp_c,
            "caustic_duration_min": caustic_wash_min,
            "final_rinse_duration_min": final_rinse_min,
            "atp_swab_rlu": atp_rlu,
            "swab_result": swab_status
        })

        # Realistic brewery final rinse conductivity decay
        c_base = 0.45
        c_0 = actual_chem_pct * 38.0

        for minute in range(0, final_rinse_min + 1):
            dead_leg_tail = 0.25 * (actual_chem_pct / 2.0) * np.exp(-0.32 * minute)
            cond = c_base + (c_0 - c_base) * np.exp(-0.68 * minute) + dead_leg_tail + np.random.normal(0, 0.015)
            cond = max(c_base, round(cond, 3))
            timeseries_rows.append({
                "cycle_id": cycle_id,
                "vessel_id": circuit["id"],
                "phase": "FINAL_RINSE",
                "minute_elapsed": minute,
                "return_conductivity_mScm": cond,
                "return_temp_c": round(max(26.0, wash_temp_c - minute * 2.8), 1),
                "flow_rate_m3h": circuit["flow_rate_m3h"],
                "supply_pressure_bar": round(supply_pressure_bar + np.random.normal(0, 0.03), 2),
                "return_pressure_bar": round(return_pressure_bar + np.random.normal(0, 0.02), 2)
            })

    df_ts = pd.DataFrame(timeseries_rows)
    df_val = pd.DataFrame(validation_rows)

    df_ts.to_csv("cip_timeseries_logs.csv", index=False)
    df_val.to_csv("cip_batch_validation.csv", index=False)
    print(f"SUCCESS: Generated {num_cycles} Brewery CIP cycles calibrated to HCF/HCUF/CCF/CCUF/AF/AUF!")


if __name__ == "__main__":
    generate_factory_cip_logs(300)
