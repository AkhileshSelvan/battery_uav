"use client";

import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { humanizeFeature } from "@/lib/labels";
import type { ModelPerformanceResponse } from "@/lib/types";
import { fmt } from "@/lib/ui";
import { Badge, Card, CardHeader } from "./primitives";

const CAPABILITY_CARDS = [
  { key: "soh", label: "Future Battery Health (%)", unit: "%" },
  { key: "capacity", label: "Usable Capacity Fade (Ah)", unit: "Ah" },
  { key: "rul", label: "Remaining Useful Life (Cycles)", unit: "cycles" },
  { key: "voltage", label: "Terminal Voltage (+10 steps)", unit: "V" },
  { key: "current", label: "Load Current (+10 steps)", unit: "A" },
  { key: "power", label: "Power Output (+10 steps)", unit: "W" },
  { key: "energy", label: "Remaining Cycle Energy", unit: "Wh" },
  { key: "temperature", label: "Cell Temperature (+10 steps)", unit: "°C" },
  { key: "anomaly", label: "Anomaly & Fault Screening", unit: "" },
];

export function ModelPerformance({
  perf,
  error,
  onRetry,
}: {
  perf: ModelPerformanceResponse | null;
  error: string | null;
  onRetry: () => void;
}) {
  const [driverKey, setDriverKey] = useState("soh");

  if (error) {
    return (
      <Card className="border-coral-line bg-coral-bg p-4 text-sm text-coral-fg">
        Failed to load forecast accuracy summary: {error}{" "}
        <button type="button" onClick={onRetry} className="ml-2 underline">
          Retry
        </button>
      </Card>
    );
  }

  if (!perf) {
    return <div className="card h-[420px] animate-pulseDot" aria-hidden />;
  }

  const activeDriver = perf.models[driverKey];
  const driverData = (activeDriver?.global_shap_importance || []).slice(0, 10).map((d) => ({
    featureLabel: humanizeFeature(d.feature),
    importance: Number(d.mean_abs_shap.toFixed(4)),
  }));

  return (
    <div className="flex flex-col gap-3">
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
        {CAPABILITY_CARDS.map(({ key, label, unit }) => {
          const m = perf.models[key];
          if (!m || !m.available) {
            return (
              <Card key={key} className="p-4">
                <div className="flex items-center justify-between">
                  <span className="eyebrow">{label}</span>
                  <Badge tone="coral">Unavailable</Badge>
                </div>
                <p className="mt-2 text-xs text-ink-mute">Forecast module not calibrated yet.</p>
              </Card>
            );
          }
          const isAnomaly = key === "anomaly";
          return (
            <Card key={key} className="p-4">
              <div className="flex items-center justify-between gap-2">
                <span className="eyebrow">{label}</span>
                <Badge tone="sage">Verified</Badge>
              </div>
              {isAnomaly ? (
                <div className="mt-2.5 space-y-1 text-xs text-ink-2">
                  <p>
                    Validation outlier screening rate:{" "}
                    <b className="num text-ink">{fmt((m.metrics?.test_statistical_anomaly_rate ?? 0) * 100, 2)}%</b>
                  </p>
                  <p className="text-ink-faint">Combines statistical pattern screening with physical safety and data-quality checks.</p>
                </div>
              ) : (
                <div className="mt-2.5 grid grid-cols-3 gap-2 text-xs">
                  <div>
                    <div className="text-[10.5px] text-ink-mute">Avg Error ({unit})</div>
                    <div className="num text-[16px] font-semibold text-ink">{fmt(m.metrics?.test_mae, 4)}</div>
                  </div>
                  <div>
                    <div className="text-[10.5px] text-ink-mute">Error Spread</div>
                    <div className="num text-[16px] font-semibold text-ink">{fmt(m.metrics?.test_rmse, 4)}</div>
                  </div>
                  <div>
                    <div className="text-[10.5px] text-ink-mute">Accuracy (R²)</div>
                    <div className="num text-[16px] font-semibold text-ink">{fmt((m.metrics?.test_r2 ?? 0) * 100, 1)}%</div>
                  </div>
                </div>
              )}
              <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-2 text-[11px] text-ink-mute">
                {!isAnomaly ? (
                  <span>
                    90% Range Coverage: <b className="num text-ink">{fmt((m.metrics?.conformal_coverage ?? 0) * 100, 1)}%</b> (±
                    {fmt(m.conformal_half_width, 3)} {unit})
                  </span>
                ) : (
                  <span>Evaluated across {m.train_groups} reference / {m.test_groups} holdout cells</span>
                )}
                <span className="num text-ink-faint">Release {m.model_version}</span>
              </div>
            </Card>
          );
        })}
      </div>

      <p className="text-[11px] text-ink-mute">
        Operational waveform models predict <b className="text-ink">+10 telemetry steps</b> ahead (spanning{" "}
        <span className="num">~93–203 s</span> depending on cell sampling rate).
      </p>

      <Card>
        <CardHeader
          title="Key Measurements Driving Forecasts (Held-Out Validation Cells)"
          sub="Shows which physical battery measurements carry the highest influence on unseen validation cells — reflects statistical association, not causal proof"
          right={
            <select
              aria-label="Select forecast capability"
              value={driverKey}
              onChange={(e) => setDriverKey(e.target.value)}
              className="h-8 rounded-[6px] border border-line bg-surface px-2.5 text-xs font-medium text-ink"
            >
              {CAPABILITY_CARDS.filter((m) => m.key !== "anomaly").map((m) => (
                <option key={m.key} value={m.key}>
                  {m.label}
                </option>
              ))}
            </select>
          }
        />
        <div className="h-[310px] p-3">
          {driverData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={driverData} layout="vertical" margin={{ top: 6, right: 24, bottom: 6, left: 160 }}>
                <CartesianGrid stroke="#EAEAEA" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11, fill: "#787774" }} />
                <YAxis type="category" dataKey="featureLabel" width={210} tick={{ fontSize: 11, fill: "#37352F" }} />
                <Tooltip contentStyle={{ border: "1px solid #EAEAEA", borderRadius: 8, fontSize: 12 }} />
                <Bar dataKey="importance" name="Relative Attribution" fill="#111111" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex h-full items-center justify-center text-xs text-ink-mute">
              Feature attribution summary not available for the selected forecast.
            </div>
          )}
        </div>
      </Card>
    </div>
  );
}
