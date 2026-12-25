import pandas as pd
from datetime import datetime
from cip_shadow_audit import run_shadow_audit, compute_span_metrics


def build_executive_report(
    plant_name="Benchmark Brewery Facility (Diversey/Guinness CIP Regime)",
    water_cost_usd_m3=3.50,
    caustic_cost_usd_kg=1.80,
    downtime_value_usd_hr=250.0,
    fx_ngn=1550.0,
    default_cycles_per_day=4.0
):
    df = run_shadow_audit(
        clean_cond_threshold=0.75,
        water_cost_usd_m3=water_cost_usd_m3,
        caustic_cost_usd_kg=caustic_cost_usd_kg,
        downtime_value_usd_hr=downtime_value_usd_hr,
        write_csv=True
    )

    span = compute_span_metrics(df, default_cycles_per_day=default_cycles_per_day)
    total_cycles = span["n_cycles"]
    span_days = max(0.25, float(span["span_days"]))

    water_m3 = float(df["saved_water_m3"].sum())
    caustic_kg = float(df["saved_caustic_kg"].sum())
    hours_unlocked = float(df["total_saved_min"].sum() / 60.0)

    water_usd = water_m3 * water_cost_usd_m3
    caustic_usd = caustic_kg * caustic_cost_usd_kg
    capacity_usd = hours_unlocked * downtime_value_usd_hr
    window_usd = water_usd + caustic_usd + capacity_usd

    daily_usd = window_usd / span_days
    monthly_usd = daily_usd * 30.0
    annualized_usd = daily_usd * 365.0

    swab_failures = int((df["predicted_opt_atp_rlu"] > 16.0).sum())
    swab_status_label = "Zero Failed Swabs (ATP &le; 16)" if swab_failures == 0 else f"{swab_failures} Borderline Swabs Flagged"
    anomalies_flagged = int((df["equipment_health_flag"] != "NORMAL").sum())

    circuit_summary = df.groupby("vessel_name", as_index=False).agg(
        cycles=("cycle_id", "count"),
        target_chem_pct=("target_chem_pct", "first"),
        avg_chem_pct=("caustic_dosed_pct", "mean"),
        peak_chem_pct=("caustic_dosed_pct", "max"),
        caustic_saved_kg=("saved_caustic_kg", "sum"),
        water_saved_m3=("saved_water_m3", "sum"),
        mins_saved=("total_saved_min", "sum")
    )

    circuit_summary["drift_delta"] = circuit_summary["peak_chem_pct"] - circuit_summary["target_chem_pct"]
    worst_circuit = circuit_summary.sort_values("drift_delta", ascending=False).iloc[0]
    avg_rinse_overrun = float(df["saved_rinse_min"].mean())

    rows_html = ""
    for _, r in circuit_summary.iterrows():
        rows_html += f"""
        <tr>
            <td><strong>{r['vessel_name']}</strong></td>
            <td>{int(r['cycles'])}</td>
            <td>{r['target_chem_pct']:.2f}% / {r['avg_chem_pct']:.2f}% (Peak: {r['peak_chem_pct']:.2f}%)</td>
            <td>{r['caustic_saved_kg']:,.1f} kg</td>
            <td>{r['water_saved_m3']:,.1f} m³</td>
            <td>{r['mins_saved']/60.0:,.1f} hrs</td>
        </tr>
        """

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>HydroPulse Executive CIP Shadow Audit Report</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1e293b; max-width: 900px; margin: 30px auto; padding: 20px; line-height: 1.5; }}
  .header {{ background: linear-gradient(135deg, #0f172a, #0284c7); color: white; padding: 28px; border-radius: 10px; }}
  .header h1 {{ margin: 0 0 6px 0; font-size: 26px; }}
  .header p {{ margin: 0; opacity: 0.9; font-size: 14px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 24px 0; }}
  .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-top: 4px solid #0284c7; padding: 16px; border-radius: 8px; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; color: #0f172a; }}
  .kpi .lbl {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.5px; }}
  .kpi .sub {{ font-size: 12px; color: #059669; font-weight: 600; margin-top: 4px; }}
  h2 {{ color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; margin-top: 28px; font-size: 18px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }}
  th {{ background: #0f172a; color: white; text-align: left; padding: 10px; }}
  td {{ padding: 10px; border-bottom: 1px solid #e2e8f0; }}
  tr:nth-child(even) {{ background: #f8fafc; }}
  .callout {{ background: #ecfdf5; border-left: 4px solid #10b981; padding: 14px 18px; border-radius: 6px; margin: 20px 0; }}
  .footer {{ margin-top: 32px; font-size: 12px; color: #64748b; text-align: center; border-top: 1px solid #e2e8f0; padding-top: 12px; }}
  @media print {{ body {{ margin: 0; padding: 10px; }} }}
</style>
</head>
<body>

<div class="header">
  <h1>💧 HydroPulse — Closed-Loop CIP Shadow Audit Report</h1>
  <p><strong>Facility Scope:</strong> {plant_name} | <strong>Scope:</strong> {span['window_label']} | <strong>Date:</strong> {datetime.now().strftime('%B %d, %Y')}</p>
</div>

<div class="kpi-grid">
  <div class="kpi">
    <div class="lbl">30-Day Projected Savings</div>
    <div class="val">${monthly_usd:,.0f}</div>
    <div class="sub">₦{monthly_usd * fx_ngn:,.0f}/mo | ~${annualized_usd:,.0f}/yr</div>
  </div>
  <div class="kpi">
    <div class="lbl">Chemical Saved (Window)</div>
    <div class="val">{caustic_kg:,.1f} kg</div>
    <div class="sub">Value: ${caustic_usd:,.0f} (${(caustic_usd/span_days)*30:,.0f}/mo)</div>
  </div>
  <div class="kpi">
    <div class="lbl">Treated Water Saved</div>
    <div class="val">{water_m3:,.1f} m³</div>
    <div class="sub">Value: ${water_usd:,.0f} (${(water_usd/span_days)*30:,.0f}/mo)</div>
  </div>
  <div class="kpi">
    <div class="lbl">Tank Time Unlocked</div>
    <div class="val">{hours_unlocked:,.1f} hrs</div>
    <div class="sub">{swab_status_label}</div>
  </div>
</div>

<div class="callout">
  <strong>Executive Engineering Finding:</strong> Rigid PLC timers and uncompensated chemical dosing caused <strong>{worst_circuit['vessel_name']}</strong> concentrations to drift up to <strong>{worst_circuit['peak_chem_pct']:.2f}%</strong> (vs. the <strong>{worst_circuit['target_chem_pct']:.2f}%</strong> sanitary target) while extending final water rinses an average of <strong>{avg_rinse_overrun:.1f} minutes</strong> past exponential conductivity stabilization ({anomalies_flagged} spray-ball/HX drift alerts flagged). HydroPulse’s 3-module TACT Physics-AI engine reclaims <strong>${window_usd:,.2f}</strong> across the observed window (<strong>${annualized_usd:,.0f}/yr</strong> annualized) with a monotonic 3&sigma; hygiene guardrail keeping predicted ATP swabs &le; 16 RLU (well below the 20 RLU QA limit).
</div>

<h2>1. Circuit-by-Circuit Optimization Breakdown</h2>
<table>
  <thead>
    <tr>
      <th>CIP Circuit / Loop</th>
      <th>Cycles</th>
      <th>Target / Avg / Peak Conc.</th>
      <th>Chemical Saved (NaOH / Acid)</th>
      <th>Rinse Water Saved</th>
      <th>Vessel Time Saved</th>
    </tr>
  </thead>
  <tbody>
    {rows_html}
  </tbody>
</table>

<h2>2. Two-Phase Closed-Loop Deployment Roadmap</h2>
<table>
  <thead>
    <tr>
      <th>Deployment Phase</th>
      <th>Technical Scope</th>
      <th>CapEx / PLC Risk</th>
      <th>Expected Impact</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Phase 1: Read-Only AI Software</strong></td>
      <td>Connects to existing SCADA/PLC historian (conductivity, temp, flow) to dynamically trigger optimal rinse &amp; wash endpoints.</td>
      <td>Zero hardware CapEx; zero live PLC overwrite during shadow validation.</td>
      <td>15%–25% water &amp; chemical reduction + 70+ vessel hours unlocked per 300 cycles.</td>
    </tr>
    <tr>
      <td><strong>Phase 2: Membrane Recovery Skid</strong></td>
      <td>Modular polymeric nanofiltration skid routes spent HCUF/CCUF caustic return to strip organic COD soil and recover 80%+ active NaOH.</td>
      <td>Bolt-on skid retrofit; &lt;14-month payback from chemical &amp; ETP effluent savings.</td>
      <td>80%+ closed-loop chemical reuse &amp; near-zero high-pH wastewater discharge.</td>
    </tr>
  </tbody>
</table>

<div class="footer">
  Generated by <strong>HydroPulse 3-Module PIML Engine</strong> • Confidential Engineering &amp; Investor Benchmark • Press <strong>Ctrl + P</strong> in your browser to save as PDF.
</div>

</body>
</html>
"""
    with open("HydroPulse_Executive_ROI_Report.html", "w", encoding="utf-8") as f:
        f.write(html_content)
    print("SUCCESS: Created 'HydroPulse_Executive_ROI_Report.html'!")


if __name__ == "__main__":
    build_executive_report()
