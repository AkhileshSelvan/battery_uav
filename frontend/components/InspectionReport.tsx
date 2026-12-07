"use client";

import { humanizeDiagnosticCode, humanizeFeature, humanizePartition } from "@/lib/labels";
import type { BatteryOverviewResponse, PredictionResponse } from "@/lib/types";
import { fmt } from "@/lib/ui";
import { evaluateDutyProfile } from "./MissionReadiness";

export function InspectionReport({
  overview,
  pred,
  generatedAt,
}: {
  overview: BatteryOverviewResponse | null;
  pred: PredictionResponse | null;
  generatedAt: string | null;
}) {
  if (!overview || !pred) return null;

  const dm = overview.direct_measurements;
  const kpi = overview.calculated_kpis;
  const qc = overview.quality_and_censoring;
  const op = pred.operational_forecast;
  const m = pred.maintenance;
  const r = pred.readiness;
  const anom = pred.anomaly;
  const stdEligibility = evaluateDutyProfile(
    { id: "standard", label: "Standard Duty (2 A)", targetMin: 30, avgW: 7.0, peakW: 8.5, requiredWh: 3.5, summary: "2 A nominal discharge" },
    overview,
    pred,
  );

  return (
    <div className="hidden print:block text-[11px] leading-snug text-ink">
      <div className="flex items-start justify-between border-b-2 border-ink pb-3">
        <div>
          <div className="text-[9.5px] font-semibold uppercase tracking-[0.12em] text-ink-mute">
            NASA Li-Ion Battery Prognostics &amp; Health Intelligence Report
          </div>
          <h1 className="mt-0.5 text-[20px] font-bold tracking-tight text-ink">
            Cell Inspection Dossier — {overview.battery_id}
          </h1>
          <p className="mt-0.5 text-[11px] text-ink-mute">
            Chemistry: {overview.chemistry} · {humanizePartition(overview.split)} · Cycle {overview.selected_cycle_idx} of{" "}
            {dm.total_valid_cycles} · Chamber Temp {fmt(dm.ambient_temperature_degC, 0)} °C · Age {fmt(dm.elapsed_days, 1)} days
          </p>
        </div>
        <div className="text-right">
          <div className="inline-block rounded border border-ink px-2 py-0.5 text-[10px] font-bold uppercase">
            {m.status} · Readiness: {r.readiness_status}
          </div>
          <div className="mt-1 text-[10px] text-ink-mute">Generated: {generatedAt || "Current Session"}</div>
        </div>
      </div>

      <section className="mt-3 rounded border border-line bg-canvas/40 p-2.5">
        <h2 className="text-[10px] font-bold uppercase tracking-[0.08em] text-ink-mute">
          1. Test Cohort, Data Quality &amp; Lifecycle Audit
        </h2>
        <div className="mt-1.5 grid grid-cols-4 gap-2 text-[10.5px]">
          <div>
            Cycle Quality: <b>{qc.is_clean_cycle ? "Verified Clean" : "Flagged"}</b>
          </div>
          <div>
            Software Crash Cohort: <b>{qc.is_crashed_cohort ? "YES (Corrupted)" : "No"}</b>
          </div>
          <div>
            Lifecycle Status: <b>{qc.is_censored ? "Ongoing (Above 80% Limit)" : `End-of-Life @ Cycle ${qc.eol_cycle_idx}`}</b>
          </div>
          <div>
            Specified End-of-Life: <b>{qc.documented_eol_Ah !== null ? `${fmt(qc.documented_eol_Ah, 1)} Ah` : "Not reached"}</b>
          </div>
          <div>
            Early Voltage Cutoffs: <b>{qc.early_voltage_cutoffs ?? 0}</b> · Partial Stops: <b>{qc.partial_test_stops ?? 0}</b>
          </div>
          <div>
            Filtered Impedance Fits: <b>{qc.invalid_eis_fits}</b>
          </div>
          <div className="col-span-2">
            Impedance Condition: <b>{qc.imp_condition_warning || `Verified @ ${fmt(dm.imp_ambient_temp_c, 0)} °C`}</b>
          </div>
        </div>
      </section>

      <section className="mt-3">
        <h2 className="border-b border-line pb-1 text-[10px] font-bold uppercase tracking-[0.08em] text-ink-mute">
          2. Cycle Measurements &amp; Engineering Health Indicators
        </h2>
        <table className="mt-1.5 w-full border-collapse text-[10.5px]">
          <thead>
            <tr className="border-b border-line bg-canvas text-left text-[9.5px] uppercase text-ink-mute">
              <th className="px-2 py-1">Indicator</th>
              <th className="px-2 py-1">Value</th>
              <th className="px-2 py-1">Source</th>
              <th className="px-2 py-1">Indicator</th>
              <th className="px-2 py-1">Value</th>
              <th className="px-2 py-1">Source</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            <tr>
              <td className="px-2 py-1 font-medium">Usable Capacity</td>
              <td className="num px-2 py-1 font-semibold">{fmt(dm.capacity_Ah, 4)} Ah</td>
              <td className="px-2 py-1 text-ink-mute">Recorded</td>
              <td className="px-2 py-1 font-medium">Battery Health (vs. Initial)</td>
              <td className="num px-2 py-1 font-semibold">{fmt(kpi.soh_initial_pct, 2)}%</td>
              <td className="px-2 py-1 text-ink-mute">Derived ({fmt(dm.initial_validated_cap_Ah, 3)} Ah init)</td>
            </tr>
            <tr>
              <td className="px-2 py-1 font-medium">Terminal Voltage / Current</td>
              <td className="num px-2 py-1">{fmt(dm.voltage_V, 3)} V / {fmt(dm.current_A, 3)} A</td>
              <td className="px-2 py-1 text-ink-mute">Recorded</td>
              <td className="px-2 py-1 font-medium">Battery Health (vs. 2.0 Ah Spec)</td>
              <td className="num px-2 py-1 font-semibold">{fmt(kpi.soh_nominal_pct, 2)}%</td>
              <td className="px-2 py-1 text-ink-mute">Derived</td>
            </tr>
            <tr>
              <td className="px-2 py-1 font-medium">Peak Cell Temperature</td>
              <td className="num px-2 py-1">{fmt(dm.max_cycle_temp_degC, 2)} °C</td>
              <td className="px-2 py-1 text-ink-mute">Recorded</td>
              <td className="px-2 py-1 font-medium">Average Power &amp; Total Energy</td>
              <td className="num px-2 py-1">{fmt(kpi.mean_cycle_power_W, 2)} W · {fmt(kpi.total_discharge_energy_Wh, 3)} Wh</td>
              <td className="px-2 py-1 text-ink-mute">Derived</td>
            </tr>
            <tr>
              <td className="px-2 py-1 font-medium">Internal Resistance (Ohmic / Transfer)</td>
              <td className="num px-2 py-1">{fmt(dm.re_mOhm, 2)} / {fmt(dm.rct_mOhm, 2)} mΩ</td>
              <td className="px-2 py-1 text-ink-mute">Recorded</td>
              <td className="px-2 py-1 font-medium">Charge / Energy Efficiency</td>
              <td className="num px-2 py-1">
                {kpi.coulombic_efficiency_pct !== null ? `${fmt(kpi.coulombic_efficiency_pct, 2)}%` : "—"} /{" "}
                {kpi.energy_efficiency_pct !== null ? `${fmt(kpi.energy_efficiency_pct, 2)}%` : "—"}
              </td>
              <td className="px-2 py-1 text-ink-mute">Derived</td>
            </tr>
          </tbody>
        </table>
      </section>

      <section className="mt-3">
        <h2 className="border-b border-line pb-1 text-[10px] font-bold uppercase tracking-[0.08em] text-ink-mute">
          3. Predictive Forecasts (90% Expected Ranges) &amp; Primary Drivers
        </h2>
        <table className="mt-1.5 w-full border-collapse text-[10.5px]">
          <thead>
            <tr className="border-b border-line bg-canvas text-left text-[9.5px] uppercase text-ink-mute">
              <th className="px-2 py-1">Forecast Target</th>
              <th className="px-2 py-1">Horizon</th>
              <th className="px-2 py-1">Forecast Value</th>
              <th className="px-2 py-1">90% Expected Range</th>
              <th className="px-2 py-1">Key Contributing Measurements</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            <tr>
              <td className="px-2 py-1 font-medium">Future Battery Health</td>
              <td className="num px-2 py-1">+{pred.soh_forecast.horizon_cycles ?? "—"} cycles</td>
              <td className="num px-2 py-1 font-semibold">
                {pred.soh_forecast.available ? `${fmt(pred.soh_forecast.predicted_soh_pct, 2)}%` : "Withheld"}
              </td>
              <td className="num px-2 py-1">
                {pred.soh_forecast.available
                  ? `${fmt(pred.soh_forecast.lower_bound, 2)} – ${fmt(pred.soh_forecast.upper_bound, 2)}%`
                  : pred.soh_forecast.reason}
              </td>
              <td className="px-2 py-1 text-[9.5px] text-ink-mute">
                {pred.soh_forecast.shap_explanation?.top_factors
                  ?.slice(0, 3)
                  .map((f) => `${humanizeFeature(f.feature)} (${f.shap_contribution >= 0 ? "+" : ""}${fmt(f.shap_contribution, 2)})`)
                  .join(", ") || "—"}
              </td>
            </tr>
            <tr>
              <td className="px-2 py-1 font-medium">Future Usable Capacity</td>
              <td className="num px-2 py-1">+{pred.capacity_forecast.horizon_cycles ?? "—"} cycles</td>
              <td className="num px-2 py-1 font-semibold">
                {pred.capacity_forecast.available ? `${fmt(pred.capacity_forecast.predicted_capacity_Ah, 3)} Ah` : "Withheld"}
              </td>
              <td className="num px-2 py-1">
                {pred.capacity_forecast.available
                  ? `${fmt(pred.capacity_forecast.lower_bound, 3)} – ${fmt(pred.capacity_forecast.upper_bound, 3)} Ah`
                  : pred.capacity_forecast.reason}
              </td>
              <td className="px-2 py-1 text-[9.5px] text-ink-mute">
                {pred.capacity_forecast.shap_explanation?.top_factors
                  ?.slice(0, 3)
                  .map((f) => `${humanizeFeature(f.feature)} (${f.shap_contribution >= 0 ? "+" : ""}${fmt(f.shap_contribution, 3)})`)
                  .join(", ") || "—"}
              </td>
            </tr>
            <tr>
              <td className="px-2 py-1 font-medium">Remaining Useful Life</td>
              <td className="px-2 py-1">80% End-of-Life</td>
              <td className="num px-2 py-1 font-semibold">
                {pred.rul_forecast.available ? `${fmt(pred.rul_forecast.predicted_rul_cycles, 1)} cycles` : "Unavailable"}
              </td>
              <td className="num px-2 py-1">
                {pred.rul_forecast.available
                  ? `${fmt(pred.rul_forecast.lower_bound, 1)} – ${fmt(pred.rul_forecast.upper_bound, 1)} cycles`
                  : pred.rul_forecast.reason}
              </td>
              <td className="px-2 py-1 text-[9.5px] text-ink-mute">
                {pred.rul_forecast.shap_explanation?.top_factors
                  ?.slice(0, 3)
                  .map((f) => `${humanizeFeature(f.feature)} (${f.shap_contribution >= 0 ? "+" : ""}${fmt(f.shap_contribution, 1)})`)
                  .join(", ") || pred.rul_forecast.reason || "—"}
              </td>
            </tr>
            {op.available ? (
              <>
                <tr>
                  <td className="px-2 py-1 font-medium">Terminal Voltage</td>
                  <td className="num px-2 py-1">+{fmt(op.horizon_seconds, 0)} s</td>
                  <td className="num px-2 py-1 font-semibold">{fmt(op.voltage?.predicted_V, 3)} V</td>
                  <td className="num px-2 py-1">{fmt(op.voltage?.lower_bound, 3)} – {fmt(op.voltage?.upper_bound, 3)} V</td>
                  <td className="px-2 py-1 text-[9.5px] text-ink-mute">Current reading: {fmt(op.voltage?.actual_now_V, 3)} V</td>
                </tr>
                <tr>
                  <td className="px-2 py-1 font-medium">Discharge Power</td>
                  <td className="num px-2 py-1">+{fmt(op.horizon_seconds, 0)} s</td>
                  <td className="num px-2 py-1 font-semibold">{fmt(op.power?.predicted_W, 2)} W</td>
                  <td className="num px-2 py-1">{fmt(op.power?.lower_bound, 2)} – {fmt(op.power?.upper_bound, 2)} W</td>
                  <td className="px-2 py-1 text-[9.5px] text-ink-mute">Current power: {fmt(op.power?.actual_now_W, 2)} W · Current: {fmt(op.current?.predicted_A, 2)} A</td>
                </tr>
                <tr>
                  <td className="px-2 py-1 font-medium">Remaining Energy &amp; Temperature</td>
                  <td className="num px-2 py-1">+{fmt(op.horizon_seconds, 0)} s</td>
                  <td className="num px-2 py-1 font-semibold">{fmt(op.energy?.predicted_remaining_Wh, 2)} Wh · {fmt(op.temperature?.predicted_degC, 2)} °C</td>
                  <td className="num px-2 py-1">{fmt(op.energy?.lower_bound, 2)}–{fmt(op.energy?.upper_bound, 2)} Wh</td>
                  <td className="px-2 py-1 text-[9.5px] text-ink-mute">Temp range: {fmt(op.temperature?.lower_bound, 2)}–{fmt(op.temperature?.upper_bound, 2)} °C</td>
                </tr>
              </>
            ) : null}
          </tbody>
        </table>
      </section>

      <section className="mt-3 grid grid-cols-2 gap-3">
        <div className="rounded border border-line p-2.5">
          <h2 className="text-[10px] font-bold uppercase tracking-[0.08em] text-ink-mute">
            4. Anomaly &amp; Fault Diagnostics ({anom.overall_category})
          </h2>
          <p className="mt-1 text-[10px] text-ink-mute">
            Statistical Pattern Deviation Index: <b className="num text-ink">{fmt(anom.statistical_anomaly_score, 4)}</b>
          </p>
          {anom.findings.length === 0 ? (
            <p className="mt-1 text-[10.5px]">No unusual operating patterns, sensor faults, or degradation risks detected.</p>
          ) : (
            <ul className="mt-1 list-disc space-y-0.5 pl-4 text-[10px]">
              {anom.findings.map((f, idx) => (
                <li key={`${f.code}-${idx}`}>
                  <b>[{humanizeDiagnosticCode(f.code)}]</b> {f.detail}
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="rounded border border-line p-2.5">
          <h2 className="text-[10px] font-bold uppercase tracking-[0.08em] text-ink-mute">
            5. Maintenance &amp; Operational Readiness
          </h2>
          <p className="mt-1 text-[10.5px]">
            <b>{m.status}:</b> {m.detected_issue}
          </p>
          <p className="mt-0.5 text-[10px] text-ink-2">{m.action}</p>
          <p className="mt-1 text-[10px]">
            <b>Standard Duty Eligibility ({stdEligibility.verdict}):</b> {stdEligibility.marginPct}% reserve margin ({stdEligibility.estMinutes} min est.). {stdEligibility.limitingFactor}
          </p>
          <p className="mt-0.5 text-[10px] text-ink-mute">
            Overall Readiness ({r.readiness_status}): {r.summary}
          </p>
        </div>
      </section>

      <section className="mt-3">
        <h2 className="border-b border-line pb-1 text-[10px] font-bold uppercase tracking-[0.08em] text-ink-mute">
          6. Executive Plain-English Assessment
        </h2>
        <div className="mt-1.5 grid grid-cols-2 gap-x-4 gap-y-1.5 text-[10px]">
          {Object.entries(pred.intelligence_brief.sections || {}).map(([k, sec]) => (
            <div key={k} className="border-b border-line/60 pb-1">
              <span className="font-semibold uppercase text-ink">{k.replace(/_/g, " ")}: </span>
              <span className="text-ink-2">{sec.text}</span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
