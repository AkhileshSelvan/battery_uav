"use client";

import { useEffect, useState } from "react";
import { AlertOctagon, CheckCircle2, ShieldAlert } from "lucide-react";
import { evaluatePack } from "@/lib/api";
import { humanizeDiagnosticCode, humanizeFeature, humanizeXaiSummary } from "@/lib/labels";
import type { BatteryPhysicsResponse, PackEvaluateResponse } from "@/lib/types";
import { cx, fmt } from "@/lib/ui";
import { Badge, Card, CardHeader, Meter } from "./primitives";

const FAULT_OPTIONS = [
  { id: "nominal", label: "Nominal" },
  { id: "coulomb_drift", label: "Coulomb Drift" },
  { id: "resistance_surge", label: "Resistance Surge" },
  { id: "thermal_excursion", label: "Thermal Excursion" },
  { id: "accelerated_fade", label: "Accelerated Fade" },
] as const;

const CHANNEL_LABELS: Record<string, string> = {
  voltage_V: "Terminal Voltage (V)",
  current_A: "Load Current (A)",
  temp_degC: "Cell Temp (°C)",
  temp_above_ambient_degC: "Temp Above Ambient (ΔT)",
  dv_dt_V_per_s: "Voltage Slope (dV/dt)",
  dT_dt_degC_per_s: "Thermal Ramp (dT/dt)",
};

export function AutoencoderXaiAndPackPanel({
  physics,
  batteryId,
  cycleIdx,
}: {
  physics: BatteryPhysicsResponse | null;
  batteryId: string;
  cycleIdx?: number;
}) {
  const [faultType, setFaultType] = useState<string>("nominal");
  const [targetCell, setTargetCell] = useState<string>("C4");
  const [pack, setPack] = useState<PackEvaluateResponse | null>(null);
  const [packLoading, setPackLoading] = useState(false);

  useEffect(() => {
    const ctrl = new AbortController();
    setPackLoading(true);
    evaluatePack(
      {
        fault_type: faultType,
        target_cell: targetCell,
        n_particles: 600,
        battery_id: batteryId,
        cycle_idx: cycleIdx,
      },
      ctrl.signal,
    )
      .then((res) => setPack(res))
      .catch(() => {
        /* ignore abort/network retry handled by parent */
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setPackLoading(false);
      });
    return () => ctrl.abort();
  }, [faultType, targetCell, batteryId, cycleIdx]);

  const ae = physics?.autoencoder_xai;
  const maxChanMse = ae?.channel_attribution?.length
    ? Math.max(1e-5, ...ae.channel_attribution.map((c) => c.reconstruction_mse))
    : 1;
  const msePctOfThreshold = ae ? Math.min(100, (ae.max_window_mse / Math.max(ae.threshold_mse_p99 * 1.5, 1e-4)) * 100) : 0;
  const tickPct = (1 / 1.5) * 100;

  return (
    <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
      {/* Left: Unsupervised Autoencoder XAI for Selected Cell */}
      <Card className="flex flex-col">
        <CardHeader
          title="Unsupervised Autoencoder XAI · Sensor Attribution"
          sub="Trained solely on healthy early-life windows · 99th-percentile MSE anomaly gate"
          right={
            ae ? (
              <Badge tone={ae.is_anomalous ? "coral" : "sage"}>
                {ae.is_anomalous ? "Anomaly Detected" : "Healthy Window"}
              </Badge>
            ) : (
              <Badge tone="neutral">Pending</Badge>
            )
          }
        />
        <div className="flex flex-1 flex-col gap-3 p-4">
          {ae ? (
            <>
              <div className="rounded-[8px] border border-line bg-canvas/60 p-3">
                <div className="mb-1.5 flex items-center justify-between text-xs">
                  <span className="text-ink-mute">Max Window Reconstruction MSE vs. p99 Threshold</span>
                  <span className="num font-semibold text-ink">
                    {fmt(ae.max_window_mse, 4)} / {fmt(ae.threshold_mse_p99, 4)} ({fmt(ae.anomaly_score_ratio, 2)}×)
                  </span>
                </div>
                <Meter value={msePctOfThreshold} tone={ae.is_anomalous ? "coral" : "sage"} tick={tickPct} />
                <p className="mt-2 text-xs text-ink-2">{humanizeXaiSummary(ae.xai_summary)}</p>
              </div>

              <div className="space-y-2">
                <div className="eyebrow !text-[10px]">Per-Channel Reconstruction Error Breakdown</div>
                {ae.channel_attribution.map((ch, idx) => {
                  const w = Math.min(100, (ch.reconstruction_mse / maxChanMse) * 100);
                  const isTop = idx === 0 && ae.is_anomalous;
                  return (
                    <div key={ch.channel} className="grid grid-cols-[175px_1fr_92px] items-center gap-2 text-xs">
                      <span className={cx("truncate", isTop ? "font-semibold text-coral-fg" : "text-ink-2")}>
                        {CHANNEL_LABELS[ch.channel] ?? humanizeFeature(ch.channel)}
                      </span>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-canvas">
                        <div
                          className={cx("h-full rounded-full", isTop ? "bg-coral" : "bg-sky-fg")}
                          style={{ width: `${w}%` }}
                        />
                      </div>
                      <span className="num text-right text-ink-mute">
                        {fmt(ch.reconstruction_mse, 3)} ({fmt(ch.share_of_total_error_pct, 0)}%)
                      </span>
                    </div>
                  );
                })}
              </div>
            </>
          ) : (
            <p className="text-xs text-ink-mute">
              {physics?.reason ?? "Select a valid NASA battery cycle to inspect Autoencoder channel errors."}
            </p>
          )}
        </div>
      </Card>

      {/* Right: 4-Cell UAV Pack Diagnostics & 4-Fault Stress Tester */}
      <Card className="flex flex-col">
        <CardHeader
          title="UAV Pack Digital Twin & 4-Fault Stress Tester"
          sub={
            pack
              ? `4S Pack (${Object.entries(pack.pack_cell_mapping).map(([c, b]) => `${c}:${b}${pack.pack_cycle_mapping?.[c] ? `@c${pack.pack_cycle_mapping[c]}` : ""}`).join(" · ")})`
              : "4S NASA pack (C1–C3 peers + C4 active cell/cycle) · EKF SoC/SoP, Coulomb drift, ΔV/ΔT rules & Autoencoder XAI"
          }
          right={
            pack ? (
              <Badge tone={pack.pack_alerts.length > 0 ? "coral" : "sage"}>
                {pack.pack_alerts.length > 0 ? `${pack.pack_alerts.length} Fault Alert${pack.pack_alerts.length > 1 ? "s" : ""}` : "Pack Nominal"}
              </Badge>
            ) : null
          }
        />
        <div className="flex flex-1 flex-col gap-3 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap gap-1.5">
              {FAULT_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setFaultType(opt.id)}
                  className={cx(
                    "rounded-[6px] border px-2.5 py-1 text-xs font-medium transition-colors",
                    faultType === opt.id
                      ? "border-ink bg-ink text-white"
                      : "border-line bg-canvas text-ink-2 hover:bg-surface",
                  )}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            <label className="flex items-center gap-1.5 text-xs text-ink-mute">
              Target
              <select
                value={targetCell}
                onChange={(e) => setTargetCell(e.target.value)}
                disabled={faultType === "nominal"}
                className="rounded-[6px] border border-line bg-surface px-2 py-1 text-xs font-semibold text-ink disabled:opacity-50"
              >
                {["C1", "C2", "C3", "C4"].map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
            </label>
          </div>

          {pack?.quarantine_notice ? (
            <div className="rounded-[8px] border border-amber-line bg-amber-bg px-3 py-2 text-xs text-amber-fg">
              {pack.quarantine_notice}
            </div>
          ) : null}

          {packLoading && !pack ? (
            <div className="h-[160px] animate-pulseDot rounded-[8px] bg-canvas" />
          ) : pack ? (
            <>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                <div className="rounded-[8px] border border-line bg-canvas/60 px-3 py-2">
                  <div className="eyebrow !text-[10px]">Pack EKF SoC</div>
                  <div className="num mt-0.5 text-lg font-semibold text-ink">{fmt(pack.pack_soc_ekf_pct, 1)}%</div>
                </div>
                <div className="rounded-[8px] border border-line bg-canvas/60 px-3 py-2">
                  <div className="eyebrow !text-[10px]">Pack Peak SoP</div>
                  <div className="num mt-0.5 text-lg font-semibold text-ink">{fmt(pack.pack_sop_discharge_kw, 3)} kW</div>
                </div>
                <div className="rounded-[8px] border border-line bg-canvas/60 px-3 py-2">
                  <div className="eyebrow !text-[10px]">Pack PF RUL</div>
                  <div className="num mt-0.5 text-lg font-semibold text-ink">
                    {fmt(pack.pack_rul_median_cycles, 0)} <span className="text-xs font-normal text-ink-mute">cyc ({pack.weakest_rul_cell})</span>
                  </div>
                </div>
                <div className="rounded-[8px] border border-line bg-canvas/60 px-3 py-2">
                  <div className="eyebrow !text-[10px]">Imbalance ΔV</div>
                  <div className="num mt-0.5 text-sm font-semibold text-ink">{fmt(pack.pack_voltage_imbalance_mv, 1)} mV</div>
                </div>
                <div className="rounded-[8px] border border-line bg-canvas/60 px-3 py-2">
                  <div className="eyebrow !text-[10px]">Thermal Spread ΔT</div>
                  <div className="num mt-0.5 text-sm font-semibold text-ink">{fmt(pack.pack_thermal_gradient_c, 1)} °C</div>
                </div>
                <div className="rounded-[8px] border border-line bg-canvas/60 px-3 py-2">
                  <div className="eyebrow !text-[10px]">AE Fault Localization</div>
                  <div className="num mt-0.5 truncate text-sm font-semibold text-ink">
                    {pack.autoencoder_pack_xai.pack_anomalous
                      ? `${pack.autoencoder_pack_xai.faulty_cell_id} · ${humanizeFeature(pack.autoencoder_pack_xai.faulty_sensor_channel)}`
                      : "None"}
                  </div>
                </div>
              </div>

              {pack.pack_alerts.length === 0 ? (
                <div className="flex items-center gap-2 rounded-[8px] border border-sage-line bg-sage-bg px-3 py-2 text-xs text-sage-fg">
                  <CheckCircle2 size={15} className="shrink-0" aria-hidden />
                  <span>All 4 cells passed EKF Coulomb drift, ΔV/ΔT thresholds, and Autoencoder MSE checks.</span>
                </div>
              ) : (
                <div className="space-y-1.5">
                  {pack.pack_alerts.map((al, i) => (
                    <div
                      key={`${al.code}-${i}`}
                      className={cx(
                        "flex items-start gap-2 rounded-[8px] border px-3 py-2 text-xs",
                        al.severity === "critical"
                          ? "border-coral-line bg-coral-bg text-coral-fg"
                          : "border-amber-line bg-amber-bg text-amber-fg",
                      )}
                    >
                      {al.severity === "critical" ? (
                        <AlertOctagon size={14} className="mt-0.5 shrink-0" aria-hidden />
                      ) : (
                        <ShieldAlert size={14} className="mt-0.5 shrink-0" aria-hidden />
                      )}
                      <div>
                        <span className="font-semibold">{humanizeDiagnosticCode(al.code)}:</span> {humanizeXaiSummary(al.detail)}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </>
          ) : null}
        </div>
      </Card>
    </div>
  );
}
