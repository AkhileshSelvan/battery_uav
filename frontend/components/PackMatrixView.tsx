"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertOctagon,
  CheckCircle2,
  Download,
  Flame,
  Pause,
  Play,
  Radio,
  RotateCcw,
  ShieldAlert,
  ShieldQuestion,
  Trash2,
  Zap,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { evaluatePack } from "@/lib/api";
import {
  humanizeDiagnosticCode,
  humanizeFaultScenario,
  humanizeXaiSummary,
} from "@/lib/labels";
import type {
  BatteryListItem,
  PackEvaluateResponse,
  PackTelemetryCellFrame,
  PackTelemetryFrame,
} from "@/lib/types";
import { cx, fmt, type Tone } from "@/lib/ui";
import { Badge, Card, CardHeader, Dot, Meter } from "./primitives";

const FAULT_OPTIONS = [
  { id: "nominal", label: "Nominal", desc: "Baseline clean 4S NASA replay" },
  { id: "coulomb_drift", label: "Coulomb Drift", desc: "+0.55 A current-sensor offset" },
  { id: "resistance_surge", label: "Resistance Surge", desc: "+0.28 Ω tab/weld sag fault" },
  { id: "thermal_excursion", label: "Thermal Excursion", desc: "+22 °C duct blockage ramp" },
  { id: "accelerated_fade", label: "Accelerated Fade", desc: "Knee-point capacity fade" },
] as const;

const SPEED_OPTIONS = [1, 5, 10] as const;

interface FaultLogEntry {
  id: string;
  timestamp: string;
  mode: "live" | "replay";
  /** Start of the first replay frame showing the fault; null if no frame shows it. */
  t_s: number | null;
  fault_scenario: string;
  severity: "critical" | "warning";
  code: string;
  detail: string;
}

const MAX_LOG_ENTRIES = 200;

// Pack alerts that have a matching per-frame register flag. `onset` lists the flags that mark
// the start of the condition; `covers` is the flag the alert row replaces in the log.
const ALERT_FLAGS: Record<string, { onset: string[]; covers: string }> = {
  PACK_IMBALANCE_AMBER: { onset: ["DV_AMBER", "DV_RED"], covers: "DV_AMBER" },
  PACK_IMBALANCE_RED: { onset: ["DV_RED"], covers: "DV_RED" },
  PACK_THERMAL_GRADIENT_AMBER: { onset: ["DT_AMBER", "DT_RED"], covers: "DT_AMBER" },
  PACK_THERMAL_GRADIENT_RED: { onset: ["DT_RED"], covers: "DT_RED" },
  COULOMB_DRIFT_FAULT: { onset: ["COULOMB_DRIFT"], covers: "COULOMB_DRIFT" },
  AUTOENCODER_XAI_ANOMALY: { onset: ["AE_ANOMALY"], covers: "AE_ANOMALY" },
  PACK_RUL_CRITICAL: { onset: ["RUL_LOW"], covers: "RUL_LOW" },
  PACK_RUL_AMBER: { onset: ["RUL_LOW"], covers: "RUL_LOW" },
};

const FLAG_DETAILS: Record<string, string> = {
  CUV_AMBER: "Cell voltage at or below 3.10 V.",
  CUV_RED: "Cell voltage at or below 2.85 V.",
  COV_AMBER: "Cell voltage at or above 4.18 V.",
  COV_RED: "Cell voltage at or above 4.22 V.",
  DV_AMBER: "Pack voltage imbalance at or above 120 mV.",
  DV_RED: "Pack voltage imbalance at or above 200 mV.",
  OTD_AMBER: "Cell temperature at or above 50 °C.",
  OTD_RED: "Cell temperature at or above 60 °C.",
  DT_AMBER: "Pack temperature spread at or above 5 °C.",
  DT_RED: "Pack temperature spread at or above 12 °C.",
  TFET_AMBER: "Estimated MOSFET temperature at or above 65 °C.",
  TFET_RED: "Estimated MOSFET temperature at or above 85 °C.",
  COULOMB_DRIFT: "EKF and Coulomb counting diverge.",
  AE_ANOMALY: "Autoencoder reconstruction error above threshold.",
  RUL_LOW: "Weakest cell RUL is at or below 15 cycles.",
};

/** One log row per pack alert and per register flag, each stamped with its first frame. */
function buildFaultEntries(
  res: PackEvaluateResponse,
  faultType: string,
  targetCell: string,
  mode: "live" | "replay",
): FaultLogEntry[] {
  const frames = res.pack_telemetry_frames ?? [];
  const scenario =
    faultType === "nominal"
      ? "Nominal Baseline"
      : `${humanizeFaultScenario(faultType)} (${targetCell})`;
  const anchor = `${res.pack_cell_mapping.C4} #${res.pack_cycle_mapping?.C4 ?? "?"}`;
  const timestamp = new Date().toLocaleTimeString();

  const firstSeen = new Map<string, number>();
  for (const frame of frames) {
    for (const flag of frame.fault_reg_flags) {
      if (!firstSeen.has(flag)) firstSeen.set(flag, frame.t_s);
    }
  }

  const entry = (
    code: string,
    severity: FaultLogEntry["severity"],
    detail: string,
    t_s: number | null,
  ): FaultLogEntry => ({
    // Stable per scenario, so re-evaluating the same scenario does not add the row again.
    id: `${anchor}|${scenario}|${code}`,
    timestamp,
    mode,
    t_s,
    fault_scenario: `${scenario} · ${anchor}`,
    severity,
    code,
    detail,
  });

  const covered = new Set<string>();
  const alertRows = res.pack_alerts.map((al) => {
    const match = ALERT_FLAGS[al.code];
    if (match) covered.add(match.covers);
    const times = (match?.onset ?? []).flatMap((f) => firstSeen.get(f) ?? []);
    return entry(
      al.code,
      al.severity === "critical" ? "critical" : "warning",
      al.detail,
      times.length > 0 ? Math.min(...times) : null,
    );
  });

  const flagRows = [...firstSeen]
    .filter(([flag]) => !covered.has(flag))
    .map(([flag, t_s]) =>
      entry(flag, flag.endsWith("_AMBER") ? "warning" : "critical", FLAG_DETAILS[flag] ?? flag, t_s),
    );

  return [...alertRows, ...flagRows].sort((a, b) => (a.t_s ?? Infinity) - (b.t_s ?? Infinity));
}

function statusToTone(status: "green" | "amber" | "red"): Tone {
  if (status === "red") return "coral";
  if (status === "amber") return "amber";
  return "sage";
}

function barHexColor(status: "green" | "amber" | "red"): string {
  if (status === "red") return "#c84b31";
  if (status === "amber") return "#c97a16";
  return "#2f7d5b";
}

function thermalTileClasses(tempC: number, isFet = false): string {
  const redLimit = isFet ? 85 : 60;
  const amberLimit = isFet ? 65 : 50;
  const warmLimit = isFet ? 52 : 38;
  if (tempC >= redLimit) return "border-coral-line bg-coral-bg text-coral-fg";
  if (tempC >= amberLimit) return "border-amber-line bg-amber-bg text-amber-fg";
  if (tempC >= warmLimit) return "border-amber-line/60 bg-amber-bg/40 text-ink";
  return "border-sage-line bg-sage-bg/60 text-sage-fg";
}

function formatBitmask(mask: number, width: number): string {
  return `0b${mask.toString(2).padStart(width, "0")}`;
}

function VoltageTooltip({
  active,
  payload,
  mapping,
}: {
  active?: boolean;
  payload?: Array<{ payload?: PackTelemetryCellFrame }>;
  mapping: Record<string, string>;
}) {
  if (!active || !payload?.length || !payload[0]?.payload) return null;
  const c = payload[0].payload;
  return (
    <div className="rounded-[8px] border border-line bg-surface px-3 py-2 text-xs shadow-sm">
      <div className="font-semibold text-ink">
        {c.cell_id} ({mapping[c.cell_id] ?? "NASA"})
      </div>
      <div className="num mt-1 space-y-0.5 text-ink-2">
        <div>Voltage: {fmt(c.voltage_v, 3)} V</div>
        <div>Δ vs Mean: {c.delta_from_mean_mv >= 0 ? "+" : ""}{fmt(c.delta_from_mean_mv, 1)} mV</div>
        <div>EKF SoC: {fmt(c.soc_ekf_pct, 1)}%</div>
        <div>Cell Temp: {fmt(c.temp_c, 1)} °C</div>
        <div>Cell Balancing: {c.balancing ? "Active Bleed" : "Idle"}</div>
      </div>
    </div>
  );
}

export function PackMatrixView({
  batteries,
  selectedId,
  onSelectId,
  cycleIdx,
  maxCycle = 100,
  onCycleIdx,
}: {
  batteries: BatteryListItem[];
  selectedId: string;
  onSelectId: (id: string) => void;
  cycleIdx?: number;
  maxCycle?: number;
  onCycleIdx?: (c: number) => void;
}) {
  const safeMaxCycle = Math.max(1, maxCycle);
  const activeCycle = Math.min(safeMaxCycle, Math.max(1, cycleIdx ?? safeMaxCycle));
  const [faultType, setFaultType] = useState<string>("nominal");
  const [targetCell, setTargetCell] = useState<string>("C4");
  const [daqMode, setDaqMode] = useState<"replay" | "live">("replay");
  const [playing, setPlaying] = useState<boolean>(true);
  const [speed, setSpeed] = useState<number>(1);
  const [frameIdx, setFrameIdx] = useState<number>(0);

  const [pack, setPack] = useState<PackEvaluateResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [faultLog, setFaultLog] = useState<FaultLogEntry[]>([]);

  // Read through a ref so a response already in flight sees the mode chosen after it was sent.
  const daqModeRef = useRef(daqMode);
  useEffect(() => {
    daqModeRef.current = daqMode;
  }, [daqMode]);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    evaluatePack(
      {
        fault_type: faultType,
        target_cell: targetCell,
        n_particles: 600,
        battery_id: selectedId,
        cycle_idx: cycleIdx,
      },
      ctrl.signal,
    )
      .then((res) => {
        setPack(res);
        const total = res.pack_telemetry_frames?.length ?? 0;
        const mode = daqModeRef.current;
        if (mode === "live" && total > 0) {
          setFrameIdx(total - 1);
        } else if (total > 0) {
          setFrameIdx(faultType === "nominal" ? 0 : Math.min(total - 1, Math.floor(total * 0.65)));
        }

        const entries = buildFaultEntries(res, faultType, targetCell, mode);
        if (entries.length > 0) {
          setFaultLog((prev) => {
            const logged = new Set(prev.map((r) => r.id));
            const fresh = entries.filter((r) => !logged.has(r.id));
            return [...fresh, ...prev].slice(0, MAX_LOG_ENTRIES);
          });
        }
      })
      .catch((e: unknown) => {
        if (!ctrl.signal.aborted) {
          setError(e instanceof Error ? e.message : String(e));
        }
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [faultType, targetCell, selectedId, cycleIdx]);

  const frames: PackTelemetryFrame[] = pack?.pack_telemetry_frames ?? [];
  const maxFrameIdx = Math.max(0, frames.length - 1);

  useEffect(() => {
    if (daqMode === "live") {
      setPlaying(false);
      if (frames.length > 0) setFrameIdx(frames.length - 1);
    }
  }, [daqMode, frames.length]);

  useEffect(() => {
    if (daqMode !== "replay" || !playing || frames.length <= 1) return;
    const intervalMs = Math.max(120, Math.round(900 / speed));
    const t = setInterval(() => {
      setFrameIdx((idx) => (idx >= maxFrameIdx ? 0 : idx + 1));
    }, intervalMs);
    return () => clearInterval(t);
  }, [daqMode, playing, speed, frames.length, maxFrameIdx]);

  const currentFrame: PackTelemetryFrame | null =
    frames.length > 0 ? frames[Math.min(frameIdx, frames.length - 1)] : null;

  const overallStatus: "green" | "amber" | "red" | "unknown" = useMemo(() => {
    // Never report GO without a current, successful evaluation.
    if (!pack || loading || error) return "unknown";
    const hasCritical = pack.pack_alerts.some((a) => a.severity === "critical");
    const hasWarning = pack.pack_alerts.some((a) => a.severity === "warning");
    if (currentFrame?.status === "red" || (hasCritical && (daqMode === "live" || (currentFrame?.progress_pct ?? 0) >= 35))) {
      return "red";
    }
    if (currentFrame?.status === "amber" || hasWarning) return "amber";
    return "green";
  }, [pack, loading, error, currentFrame, daqMode]);

  const bannerCopy =
    overallStatus === "unknown"
      ? error
        ? {
            title: "TELEMETRY ERROR",
            sub: "Pack evaluation failed — no Go / No-Go decision is available.",
          }
        : {
            title: "EVALUATING / NO TELEMETRY",
            sub: "Waiting for pack telemetry — no Go / No-Go decision yet.",
          }
      : overallStatus === "red"
      ? {
          title: "NO-GO · CRITICAL PACK FAULT",
          sub: "Hard electrical, thermal, or Autoencoder XAI limit breached — abort takeoff / initiate immediate Return-to-Home.",
        }
      : overallStatus === "amber"
        ? {
            title: "ADVISORY · DERATE / MONITOR",
            sub: "Warning threshold or active cell balancing detected — apply climb power derate and monitor weakest cell.",
          }
        : {
            title: "GO · PACK NOMINAL",
            sub: "All series cells within Vc, ΔV, Tc, ΔTpack, Tfet, EKF Coulomb-drift, and Autoencoder MSE envelopes.",
          };

  const exportLog = (format: "csv" | "json") => {
    const payload =
      format === "json"
        ? JSON.stringify(
            {
              exported_at: new Date().toISOString(),
              pack_cell_mapping: pack?.pack_cell_mapping ?? {},
              fault_scenario: faultType,
              target_cell: targetCell,
              events: faultLog,
            },
            null,
            2,
          )
        : [
            "timestamp,mode,elapsed_s,scenario,severity,code,detail",
            ...faultLog.map(
              (r) =>
                `"${r.timestamp}","${r.mode}",${r.t_s ?? ""},"${r.fault_scenario}","${r.severity}","${r.code}","${r.detail.replace(/"/g, '""')}"`,
            ),
          ].join("\n");

    const blob = new Blob([payload], { type: format === "json" ? "application/json" : "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `uav_ivhm_fault_log_${selectedId}_${faultType}.${format}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const cellMapping = pack?.pack_cell_mapping ?? {};
  const aePack = pack?.autoencoder_pack_xai;
  const aeRatioPct = aePack
    ? Math.min(100, (aePack.highest_cell_mse / Math.max(aePack.threshold_mse_p99 * 1.5, 1e-4)) * 100)
    : 0;

  return (
    <div className="flex flex-col gap-3">
      {/* Top View 1 + View 2 Go/No-Go Banner & Live/Replay Transport Bar */}
      <Card>
        <div
          className={cx(
            "flex flex-wrap items-center justify-between gap-3 border-b px-4 py-3",
            overallStatus === "unknown"
              ? "border-line bg-canvas text-ink-2"
              : overallStatus === "red"
                ? "border-coral-line bg-coral-bg text-coral-fg"
                : overallStatus === "amber"
                  ? "border-amber-line bg-amber-bg text-amber-fg"
                  : "border-sage-line bg-sage-bg text-sage-fg",
          )}
        >
          <div className="flex items-start gap-2.5">
            {overallStatus === "unknown" ? (
              <ShieldQuestion size={20} className="mt-0.5 shrink-0" aria-hidden />
            ) : overallStatus === "red" ? (
              <AlertOctagon size={20} className="mt-0.5 shrink-0" aria-hidden />
            ) : overallStatus === "amber" ? (
              <ShieldAlert size={20} className="mt-0.5 shrink-0" aria-hidden />
            ) : (
              <CheckCircle2 size={20} className="mt-0.5 shrink-0" aria-hidden />
            )}
            <div>
              <div className="text-sm font-bold tracking-[0.04em]">{bannerCopy.title}</div>
              <p className="text-xs opacity-90">{bannerCopy.sub}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {overallStatus === "unknown" ? (
              <Badge tone="neutral">Protection Flags · —</Badge>
            ) : currentFrame && currentFrame.fault_reg_flags.length > 0 ? (
              currentFrame.fault_reg_flags.map((fl) => (
                <Badge key={fl} tone={fl.endsWith("_AMBER") ? "amber" : "coral"}>
                  {humanizeDiagnosticCode(fl)}
                </Badge>
              ))
            ) : (
              <Badge tone="sage">Protection Flags · Clear</Badge>
            )}
          </div>
        </div>

        {/* Mode toggle, Replay transport, Anchor Cell & 4-Fault Injector */}
        <div className="flex flex-col gap-3 p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex rounded-[7px] border border-line bg-canvas p-0.5">
                <button
                  type="button"
                  onClick={() => setDaqMode("replay")}
                  className={cx(
                    "flex items-center gap-1.5 rounded-[5px] px-2.5 py-1 text-xs font-medium",
                    daqMode === "replay" ? "bg-ink text-white" : "text-ink-mute hover:text-ink",
                  )}
                >
                  <Activity size={13} aria-hidden /> Replay Log
                </button>
                <button
                  type="button"
                  onClick={() => setDaqMode("live")}
                  className={cx(
                    "flex items-center gap-1.5 rounded-[5px] px-2.5 py-1 text-xs font-medium",
                    daqMode === "live" ? "bg-ink text-white" : "text-ink-mute hover:text-ink",
                  )}
                >
                  <Radio size={13} aria-hidden /> Live DAQ
                </button>
              </div>

              {daqMode === "replay" ? (
                <>
                  <button
                    type="button"
                    onClick={() => setPlaying((p) => !p)}
                    className="flex items-center gap-1.5 rounded-[6px] border border-line bg-surface px-2.5 py-1 text-xs font-medium text-ink hover:bg-canvas"
                  >
                    {playing ? <Pause size={13} aria-hidden /> : <Play size={13} aria-hidden />}
                    {playing ? "Pause" : "Play"}
                  </button>
                  <button
                    type="button"
                    onClick={() => setFrameIdx(0)}
                    className="flex items-center gap-1 rounded-[6px] border border-line bg-surface px-2 py-1 text-xs text-ink-2 hover:bg-canvas"
                    title="Restart replay"
                  >
                    <RotateCcw size={13} aria-hidden />
                  </button>
                  <div className="inline-flex rounded-[6px] border border-line bg-canvas p-0.5">
                    {SPEED_OPTIONS.map((sp) => (
                      <button
                        key={sp}
                        type="button"
                        onClick={() => setSpeed(sp)}
                        className={cx(
                          "rounded-[4px] px-2 py-0.5 text-[11px] font-semibold",
                          speed === sp ? "bg-ink text-white" : "text-ink-mute hover:text-ink",
                        )}
                      >
                        {sp}×
                      </button>
                    ))}
                  </div>
                </>
              ) : (
                <Badge tone="sage">
                  <Dot tone="sage" pulse /> STREAM LOCKED · LATEST FRAME
                </Badge>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-3 text-xs">
              <label className="flex items-center gap-1.5 text-ink-mute">
                C4 Anchor Cell
                <select
                  value={selectedId}
                  onChange={(e) => onSelectId(e.target.value)}
                  className="rounded-[6px] border border-line bg-surface px-2 py-1 text-xs font-semibold text-ink"
                >
                  {batteries.map((b) => (
                    <option key={b.battery_id} value={b.battery_id}>
                      {b.battery_id} ({b.split})
                    </option>
                  ))}
                </select>
              </label>

              {onCycleIdx ? (
                <label className="flex items-center gap-1.5 text-ink-mute">
                  Aging Cycle
                  <input
                    type="range"
                    min={1}
                    max={safeMaxCycle}
                    step={1}
                    value={activeCycle}
                    onChange={(e) => onCycleIdx(Number(e.target.value))}
                    aria-label="Aging cycle index"
                    className="w-24 accent-ink"
                  />
                  <span className="num font-semibold text-ink">
                    #{activeCycle}
                    <span className="font-normal text-ink-mute"> / {safeMaxCycle}</span>
                  </span>
                </label>
              ) : null}

              <label className="flex items-center gap-1.5 text-ink-mute">
                Fault Target
                <select
                  value={targetCell}
                  onChange={(e) => setTargetCell(e.target.value)}
                  disabled={faultType === "nominal"}
                  className="rounded-[6px] border border-line bg-surface px-2 py-1 text-xs font-semibold text-ink disabled:opacity-50"
                >
                  {["C1", "C2", "C3", "C4"].map((c) => (
                    <option key={c} value={c}>
                      {c} {cellMapping[c] ? `(${cellMapping[c]})` : ""}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </div>

          {/* Replay Timeline Scrubber */}
          {frames.length > 0 && currentFrame ? (
            <div className="flex items-center gap-3 rounded-[8px] border border-line bg-canvas/60 px-3 py-2 text-xs">
              <span className="eyebrow !text-[10px] shrink-0">Mission Timeline</span>
              <input
                type="range"
                min={0}
                max={maxFrameIdx}
                value={Math.min(frameIdx, maxFrameIdx)}
                disabled={daqMode === "live"}
                onChange={(e) => {
                  setPlaying(false);
                  setFrameIdx(Number(e.target.value));
                }}
                aria-label="Replay frame timeline"
                className="w-full accent-ink disabled:opacity-50"
              />
              <span className="num shrink-0 font-semibold text-ink">
                t = {fmt(currentFrame.t_s, 0)} s ({fmt(currentFrame.progress_pct, 0)}%)
              </span>
            </div>
          ) : null}

          {/* 4 Synthetic Fault Injection Controls */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap gap-1.5">
              {FAULT_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setFaultType(opt.id)}
                  title={opt.desc}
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
            {loading ? <span className="text-xs text-ink-mute">Evaluating pack digital twin…</span> : null}
          </div>

          {pack?.quarantine_notice ? (
            <div className="rounded-[8px] border border-amber-line bg-amber-bg px-3 py-2 text-xs text-amber-fg">
              {pack.quarantine_notice}
            </div>
          ) : null}

          {error ? (
            <div className="rounded-[8px] border border-coral-line bg-coral-bg px-3 py-2 text-xs text-coral-fg">
              Pack evaluation error: {error}
            </div>
          ) : null}
        </div>
      </Card>

      {/* Pack Overview KPI Strip */}
      {pack && currentFrame ? (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-6">
          <Card className="px-3.5 py-3">
            <div className="eyebrow !text-[10px]">Pack EKF SoC</div>
            <div className="num mt-1 text-xl font-semibold text-ink">{fmt(currentFrame.pack_soc_pct, 1)}%</div>
            <div className="mt-0.5 text-[11px] text-ink-mute">Weakest cell limited</div>
          </Card>
          <Card className="px-3.5 py-3">
            <div className="eyebrow !text-[10px]">Stack Vpack / Ipack</div>
            <div className="num mt-1 text-xl font-semibold text-ink">{fmt(currentFrame.pack_voltage_v, 2)} V</div>
            <div className="num mt-0.5 text-[11px] text-ink-mute">Load: {fmt(currentFrame.pack_current_a, 2)} A</div>
          </Card>
          <Card className="px-3.5 py-3">
            <div className="eyebrow !text-[10px]">Available Power (SoP)</div>
            <div className="num mt-1 text-xl font-semibold text-ink">{fmt(currentFrame.pack_sop_kw, 3)} kW</div>
            <div className="mt-0.5 text-[11px] text-ink-mute">Peak: {fmt(pack.pack_sop_discharge_kw, 3)} kW</div>
          </Card>
          <Card className="px-3.5 py-3">
            <div className="eyebrow !text-[10px]">Est. Endurance</div>
            <div className="num mt-1 text-xl font-semibold text-ink">{fmt(currentFrame.estimated_endurance_min, 1)} min</div>
            <div className="mt-0.5 text-[11px] text-ink-mute">At current discharge rate</div>
          </Card>
          <Card className="px-3.5 py-3">
            <div className="eyebrow !text-[10px]">Weakest Cell ID</div>
            <div className="num mt-1 text-xl font-semibold text-ink">{pack.weakest_rul_cell}</div>
            <div className="mt-0.5 text-[11px] text-ink-mute">
              {cellMapping[pack.weakest_rul_cell] ?? "—"} · SoP lim: {pack.weakest_sop_cell}
            </div>
          </Card>
          <Card className="px-3.5 py-3">
            <div className="eyebrow !text-[10px]">Pack PF RUL (Median)</div>
            <div className="num mt-1 text-xl font-semibold text-ink">{fmt(pack.pack_rul_median_cycles, 0)} cyc</div>
            <div className="mt-0.5 text-[11px] text-ink-mute">Coulomb drift: {fmt(pack.max_coulomb_drift_pct, 1)}%</div>
          </Card>
        </div>
      ) : null}

      {/* CORE VIEW 2: Cell-Level Voltage Matrix & Thermal Heatmap */}
      {pack && currentFrame ? (
        <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
          {/* Left: Vc1..Vc4 Bar Chart + Amber/Red Thresholds + BAL_STAT Matrix */}
          <Card className="flex flex-col">
            <CardHeader
              title="Cell-Level Voltage & Balancing Matrix (Vc1–Vc4)"
              sub="Amber: ≤ 3.10 V / ≥ 4.18 V · Red: ≤ 2.85 V / ≥ 4.22 V · Imbalance ΔV Amber ≥ 120 mV, Red ≥ 200 mV"
              right={
                <Badge
                  className="normal-case"
                  tone={
                    currentFrame.pack_dv_mv >= 200
                      ? "coral"
                      : currentFrame.pack_dv_mv >= 120
                        ? "amber"
                        : "sage"
                  }
                >
                  <Zap size={12} aria-hidden /> ΔV = {fmt(currentFrame.pack_dv_mv, 1)} mV
                </Badge>
              }
            />
            <div className="flex flex-1 flex-col gap-3 p-4">
              <div className="h-[240px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={currentFrame.cells} margin={{ top: 16, right: 74, left: 0, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" vertical={false} />
                    <XAxis dataKey="cell_id" tick={{ fontSize: 12 }} />
                    <YAxis domain={[1.5, 4.4]} ticks={[1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.4]} tick={{ fontSize: 11 }} unit=" V" />
                    <Tooltip content={<VoltageTooltip mapping={cellMapping} />} />
                    <ReferenceLine y={4.22} stroke="#c84b31" strokeDasharray="4 4" label={{ value: "COV 4.22V", position: "right", dy: -5, fontSize: 10, fill: "#c84b31" }} />
                    <ReferenceLine y={4.18} stroke="#c97a16" strokeDasharray="3 3" label={{ value: "4.18V", position: "right", dy: 6, fontSize: 10, fill: "#c97a16" }} />
                    <ReferenceLine y={3.1} stroke="#c97a16" strokeDasharray="3 3" label={{ value: "3.10V", position: "right", dy: -3, fontSize: 10, fill: "#c97a16" }} />
                    <ReferenceLine y={2.85} stroke="#c84b31" strokeDasharray="4 4" label={{ value: "CUV 2.85V", position: "right", dy: 5, fontSize: 10, fill: "#c84b31" }} />
                    <Bar dataKey="voltage_v" radius={[5, 5, 0, 0]} maxBarSize={56}>
                      {currentFrame.cells.map((c) => (
                        <Cell key={c.cell_id} fill={barHexColor(c.status)} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>

              {/* Active Cell Balancing Indicators */}
              <div className="rounded-[8px] border border-line bg-canvas/60 p-3">
                <div className="mb-2 flex items-center justify-between">
                  <span className="eyebrow !text-[10px]">Active Cell Balancing Matrix</span>
                  <span className="num rounded bg-surface px-2 py-0.5 font-mono text-[11px] font-semibold text-ink border border-line">
                    Balancing Bitmask: {formatBitmask(currentFrame.bal_stat_mask, currentFrame.cells.length)}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                  {currentFrame.cells.map((c) => (
                    <div
                      key={c.cell_id}
                      className={cx(
                        "rounded-[7px] border px-2.5 py-2 text-xs",
                        c.balancing
                          ? "border-amber-line bg-amber-bg text-amber-fg"
                          : "border-line bg-surface text-ink",
                      )}
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-semibold">{c.cell_id}</span>
                        <Badge tone={c.balancing ? "amber" : "neutral"} className="!px-1.5 !py-0 !text-[10px]">
                          {c.balancing ? "BAL ON" : "IDLE"}
                        </Badge>
                      </div>
                      <div className="num mt-1 font-semibold">{fmt(c.voltage_v, 3)} V</div>
                      <div className="num text-[11px] opacity-80">
                        {c.delta_from_mean_mv >= 0 ? "+" : ""}{fmt(c.delta_from_mean_mv, 1)} mV · {fmt(c.soc_ekf_pct, 0)}%
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </Card>

          {/* Right: Thermal Heatmap (Tc1..Tc4 + Tfet) + ΔTpack & dT/dt */}
          <Card className="flex flex-col">
            <CardHeader
              title="Pack Thermal Heatmap (Tc1–Tc4 & MOSFET Tfet)"
              sub="Cell Amber ≥ 50 °C / Red ≥ 60 °C · ΔTpack Amber ≥ 5 °C / Red ≥ 12 °C · Tfet Amber ≥ 65 °C / Red ≥ 85 °C"
              right={
                <Badge
                  tone={
                    currentFrame.pack_dt_c >= 12
                      ? "coral"
                      : currentFrame.pack_dt_c >= 5
                        ? "amber"
                        : "sage"
                  }
                >
                  <Flame size={12} aria-hidden /> ΔT = {fmt(currentFrame.pack_dt_c, 1)} °C
                </Badge>
              }
            />
            <div className="flex flex-1 flex-col gap-3 p-4">
              {/* Cell Thermal Tiles */}
              <div className="grid grid-cols-2 gap-2.5">
                {currentFrame.cells.map((c, idx) => (
                  <div
                    key={c.cell_id}
                    className={cx(
                      "flex flex-col justify-between rounded-[9px] border p-3.5 transition-colors",
                      thermalTileClasses(c.temp_c, false),
                    )}
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold">
                        Tc{idx + 1} · {c.cell_id} ({cellMapping[c.cell_id] ?? "NASA"})
                      </span>
                      <span className="num text-[11px] opacity-85">
                        {c.dT_dt_c_per_min >= 0 ? "+" : ""}{fmt(c.dT_dt_c_per_min, 2)} °C/m
                      </span>
                    </div>
                    <div className="num mt-2 text-2xl font-bold">{fmt(c.temp_c, 1)} °C</div>
                    <div className="mt-1 flex items-center justify-between text-[11px] opacity-85">
                      <span>Limit: 50 / 60 °C</span>
                      <span>{c.temp_c >= 60 ? "OTD CRITICAL" : c.temp_c >= 50 ? "HIGH TEMP" : "NOMINAL"}</span>
                    </div>
                  </div>
                ))}
              </div>

              {/* Dedicated BMS PCB / MOSFET Tfet Heatmap Tile */}
              <div
                className={cx(
                  "flex flex-wrap items-center justify-between gap-3 rounded-[9px] border px-4 py-3 transition-colors",
                  thermalTileClasses(currentFrame.tfet_c, true),
                )}
              >
                <div>
                  <div className="text-xs font-semibold uppercase tracking-[0.05em]">
                    BMS MOSFET / PCB Sensor · Tfet
                  </div>
                  <div className="mt-0.5 text-[11px] opacity-85">
                    High-current contact &amp; RDS(on) thermal overload monitor (Amber ≥ 65 °C · Red ≥ 85 °C)
                  </div>
                </div>
                <div className="text-right">
                  <div className="num text-2xl font-bold">{fmt(currentFrame.tfet_c, 1)} °C</div>
                  <div className="num text-[11px] opacity-85">
                    Peak cycle: {fmt(pack.pack_tfet_max_c ?? currentFrame.tfet_c, 1)} °C
                  </div>
                </div>
              </div>

              {/* Thermal Gradient & Ramp Summary */}
              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-[8px] border border-line bg-canvas/60 px-3 py-2">
                  <div className="eyebrow !text-[10px]">Pack Thermal Spread (ΔTpack)</div>
                  <div className="num mt-0.5 text-base font-semibold text-ink">
                    {fmt(currentFrame.pack_dt_c, 2)} °C{" "}
                    <span className="text-xs font-normal text-ink-mute">(max {fmt(pack.pack_thermal_gradient_c, 1)} °C)</span>
                  </div>
                </div>
                <div className="rounded-[8px] border border-line bg-canvas/60 px-3 py-2">
                  <div className="eyebrow !text-[10px]">Peak Heating Rate (dT/dt)</div>
                  <div className="num mt-0.5 text-base font-semibold text-ink">
                    {currentFrame.max_dT_dt_c_per_min >= 0 ? "+" : ""}
                    {fmt(currentFrame.max_dT_dt_c_per_min, 2)} °C/min
                  </div>
                </div>
              </div>
            </div>
          </Card>
        </div>
      ) : null}

      {/* XAI Root-Cause Attribution & Exportable Fault Log */}
      {pack ? (
        <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
          <Card className="flex flex-col">
            <CardHeader
              title="Autoencoder Pack XAI & Root-Cause Attribution"
              sub="Unsupervised healthy-baseline reconstruction MSE localized across pack cells & sensors"
              right={
                <Badge tone={aePack?.pack_anomalous ? "coral" : "sage"}>
                  {aePack?.pack_anomalous ? `Fault: ${aePack.faulty_cell_id}` : "AE Nominal"}
                </Badge>
              }
            />
            <div className="flex flex-1 flex-col gap-3 p-4">
              {aePack ? (
                <div className="rounded-[8px] border border-line bg-canvas/60 p-3">
                  <div className="mb-1.5 flex items-center justify-between text-xs">
                    <span className="text-ink-mute">Highest Cell MSE vs. p99 Threshold</span>
                    <span className="num font-semibold text-ink">
                      {fmt(aePack.highest_cell_mse, 4)} / {fmt(aePack.threshold_mse_p99, 4)}
                    </span>
                  </div>
                  <Meter value={aeRatioPct} tone={aePack.pack_anomalous ? "coral" : "sage"} tick={(1 / 1.5) * 100} />
                  <p className="mt-2 text-xs text-ink-2">{humanizeXaiSummary(aePack.xai_summary)}</p>
                </div>
              ) : null}

              {pack.pack_alerts.length === 0 ? (
                <div className="flex items-center gap-2 rounded-[8px] border border-sage-line bg-sage-bg px-3 py-2 text-xs text-sage-fg">
                  <CheckCircle2 size={14} className="shrink-0" aria-hidden />
                  <span>No active Amber or Red alerts for current scenario. Inject a fault above to verify XAI detection.</span>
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
            </div>
          </Card>

          <Card className="flex flex-col">
            <CardHeader
              title="Exportable IVHM Fault & Diagnostics Log"
              sub={`${faultLog.length} recorded event${faultLog.length === 1 ? "" : "s"} in current session`}
              right={
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={faultLog.length === 0}
                    onClick={() => exportLog("csv")}
                    className="flex items-center gap-1 rounded-[6px] border border-line bg-surface px-2.5 py-1 text-xs font-medium text-ink hover:bg-canvas disabled:opacity-40"
                  >
                    <Download size={12} aria-hidden /> CSV
                  </button>
                  <button
                    type="button"
                    disabled={faultLog.length === 0}
                    onClick={() => exportLog("json")}
                    className="flex items-center gap-1 rounded-[6px] border border-line bg-surface px-2.5 py-1 text-xs font-medium text-ink hover:bg-canvas disabled:opacity-40"
                  >
                    <Download size={12} aria-hidden /> JSON
                  </button>
                  <button
                    type="button"
                    disabled={faultLog.length === 0}
                    onClick={() => setFaultLog([])}
                    className="flex items-center gap-1 rounded-[6px] border border-line bg-surface px-2 py-1 text-xs text-ink-mute hover:bg-canvas disabled:opacity-40"
                    title="Clear log"
                  >
                    <Trash2 size={12} aria-hidden />
                  </button>
                </div>
              }
            />
            <div className="max-h-[240px] flex-1 overflow-auto p-3">
              {faultLog.length === 0 ? (
                <p className="px-1 py-4 text-center text-xs text-ink-mute">
                  Fault events appear automatically whenever an Amber or Red condition triggers. Try clicking{" "}
                  <strong>Resistance Surge</strong> or <strong>Thermal Excursion</strong> above.
                </p>
              ) : (
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-line text-[10px] uppercase tracking-[0.05em] text-ink-mute">
                      <th className="py-1.5 pr-2">Time</th>
                      <th className="py-1.5 pr-2">Onset</th>
                      <th className="py-1.5 pr-2">Scenario</th>
                      <th className="py-1.5 pr-2">Code</th>
                      <th className="py-1.5">Detail</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {faultLog.map((row) => (
                      <tr key={row.id} className="align-top">
                        <td className="num whitespace-nowrap py-1.5 pr-2 text-ink-mute">{row.timestamp}</td>
                        <td className="num whitespace-nowrap py-1.5 pr-2 text-ink-mute">
                          {row.t_s === null ? "—" : `${fmt(row.t_s, 0)} s`}
                        </td>
                        <td className="whitespace-nowrap py-1.5 pr-2 font-medium text-ink">{row.fault_scenario}</td>
                        <td className="whitespace-nowrap py-1.5 pr-2">
                          <Badge tone={statusToTone(row.severity === "critical" ? "red" : "amber")} className="!px-1.5 !py-0 !text-[10px]">
                            {humanizeDiagnosticCode(row.code)}
                          </Badge>
                        </td>
                        <td className="py-1.5 text-ink-2">{humanizeXaiSummary(row.detail)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </Card>
        </div>
      ) : null}
    </div>
  );
}