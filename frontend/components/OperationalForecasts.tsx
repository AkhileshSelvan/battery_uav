"use client";

import { useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { PredictionResponse } from "@/lib/types";
import { cx, fmt } from "@/lib/ui";
import { Badge, Card, CardHeader } from "./primitives";

type OpTab = "voltage" | "current" | "power" | "energy" | "temperature";

const OP_META: Record<OpTab, { label: string; unit: string; actualKey: string; predKey: string }> = {
  voltage: { label: "Terminal Voltage Forecast", unit: "V", actualKey: "actual_future_voltage_V", predKey: "pred_voltage_V" },
  current: { label: "Discharge Current Forecast", unit: "A", actualKey: "actual_future_current_A", predKey: "pred_current_A" },
  power: { label: "Power Output Forecast (P = V × I)", unit: "W", actualKey: "actual_future_power_W", predKey: "pred_power_W" },
  energy: { label: "Remaining Cycle Energy", unit: "Wh", actualKey: "actual_rem_energy_Wh", predKey: "pred_rem_energy_Wh" },
  temperature: { label: "Cell Temperature Forecast", unit: "°C", actualKey: "actual_future_temp_degC", predKey: "pred_temp_degC" },
};

export function OperationalForecasts({ pred }: { pred: PredictionResponse | null }) {
  const [tab, setTab] = useState<OpTab>("power");

  if (!pred) {
    return <div className="card h-[360px] animate-pulseDot" aria-hidden />;
  }

  const op = pred.operational_forecast;
  const meta = OP_META[tab];

  let summaryStats: { now?: number; actualFuture?: number; predicted?: number; lo?: number; hi?: number } = {};
  if (op.available) {
    if (tab === "voltage" && op.voltage) {
      summaryStats = {
        now: op.voltage.actual_now_V, actualFuture: op.voltage.actual_future_V,
        predicted: op.voltage.predicted_V, lo: op.voltage.lower_bound, hi: op.voltage.upper_bound,
      };
    } else if (tab === "current" && op.current) {
      summaryStats = {
        now: op.current.actual_now_A, actualFuture: op.current.actual_future_A,
        predicted: op.current.predicted_A, lo: op.current.lower_bound, hi: op.current.upper_bound,
      };
    } else if (tab === "power" && op.power) {
      summaryStats = {
        now: op.power.actual_now_W, actualFuture: op.power.actual_future_W,
        predicted: op.power.predicted_W, lo: op.power.lower_bound, hi: op.power.upper_bound,
      };
    } else if (tab === "energy" && op.energy) {
      summaryStats = {
        now: op.energy.cumulative_delivered_Wh, actualFuture: op.energy.actual_remaining_Wh,
        predicted: op.energy.predicted_remaining_Wh, lo: op.energy.lower_bound, hi: op.energy.upper_bound,
      };
    } else if (tab === "temperature" && op.temperature) {
      summaryStats = {
        now: op.temperature.actual_now_degC, actualFuture: op.temperature.actual_future_degC,
        predicted: op.temperature.predicted_degC, lo: op.temperature.lower_bound, hi: op.temperature.upper_bound,
      };
    }
  }

  return (
    <Card className="flex flex-col">
      <CardHeader
        title={`Short-Horizon Operational Forecast · ${meta.label}`}
        sub={
          op.available
            ? `Cycle ${op.cycle_idx} · Looking +10 steps (+${fmt(op.horizon_seconds, 0)} s) ahead across discharge profile`
            : op.reason
        }
        right={
          <div role="group" aria-label="Operational forecast target" className="flex flex-wrap rounded-[8px] border border-line p-0.5">
            {(Object.keys(OP_META) as OpTab[]).map((k) => (
              <button
                key={k}
                type="button"
                aria-pressed={tab === k}
                onClick={() => setTab(k)}
                className={cx(
                  "rounded-[6px] px-2.5 py-1 text-xs font-medium",
                  tab === k ? "bg-ink text-white" : "text-ink-mute hover:bg-canvas",
                )}
              >
                {k === "energy" ? "Energy" : k.charAt(0).toUpperCase() + k.slice(1)}
              </button>
            ))}
          </div>
        }
      />
      {op.available ? (
        <div className="flex flex-col gap-3 p-4">
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
            <div className="rounded-[8px] border border-line bg-canvas px-3 py-2">
              <div className="eyebrow !text-[10px]">{tab === "energy" ? "Delivered So Far" : "Current Reading"}</div>
              <div className="num text-base font-semibold text-ink">{fmt(summaryStats.now, 3)} {meta.unit}</div>
            </div>
            <div className="rounded-[8px] border border-line bg-canvas px-3 py-2">
              <div className="eyebrow !text-[10px]">Observed Future</div>
              <div className="num text-base font-semibold text-ink">{fmt(summaryStats.actualFuture, 3)} {meta.unit}</div>
            </div>
            <div className="rounded-[8px] border border-sage-line bg-sage-bg px-3 py-2">
              <div className="eyebrow !text-[10px]">AI Forecast</div>
              <div className="num text-base font-semibold text-sage-fg">{fmt(summaryStats.predicted, 3)} {meta.unit}</div>
            </div>
            <div className="rounded-[8px] border border-line bg-canvas px-3 py-2">
              <div className="eyebrow !text-[10px]">90% Expected Range</div>
              <div className="num text-sm font-medium text-ink">{fmt(summaryStats.lo, 2)} – {fmt(summaryStats.hi, 2)} {meta.unit}</div>
            </div>
          </div>

          <div className="h-[270px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={pred.operational_trajectory} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
                <CartesianGrid stroke="#EAEAEA" vertical={false} />
                <XAxis dataKey="time_s" tick={{ fontSize: 11, fill: "#787774" }} tickFormatter={(v) => `${v}s`} />
                <YAxis tick={{ fontSize: 11, fill: "#787774" }} width={52} tickFormatter={(v) => fmt(Number(v), tab === "voltage" ? 2 : 1)} />
                <Tooltip
                  contentStyle={{ border: "1px solid #EAEAEA", borderRadius: 8, fontSize: 12, boxShadow: "none" }}
                  labelFormatter={(t) => `Elapsed Time: ${t} s`}
                  formatter={(v, n) => [`${fmt(Number(v), 3)} ${meta.unit}`, String(n)]}
                />
                <Legend verticalAlign="top" height={28} iconType="plainline" wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey={meta.actualKey} name="Observed Value" stroke="#111111" strokeWidth={2} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey={meta.predKey} name="AI Forecast" stroke="#1F6C9F" strokeWidth={2} strokeDasharray="5 3" dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      ) : (
        <div className="p-4">
          <Badge tone="amber">Unavailable</Badge>
          <p className="mt-2 text-xs text-ink-mute">{op.reason}</p>
        </div>
      )}
    </Card>
  );
}
