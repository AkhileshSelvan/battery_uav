"use client";

import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { BatteryHistoryResponse } from "@/lib/types";
import { fmt } from "@/lib/ui";
import { Card, CardHeader } from "./primitives";

const AXIS = { fontSize: 11, fill: "#787774" };
const TIP = { border: "1px solid #EAEAEA", borderRadius: 8, fontSize: 12, boxShadow: "none" };

export function DegradationCharts({
  history,
  selectedCycle,
}: {
  history: BatteryHistoryResponse | null;
  selectedCycle?: number | null;
}) {
  if (!history) {
    return (
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <div className="card h-[310px] animate-pulseDot" aria-hidden />
        <div className="card h-[310px] animate-pulseDot" aria-hidden />
      </div>
    );
  }

  const rows = history.cycle_history;
  const hasImp = rows.some((r) => r.re_mOhm !== null || r.rct_mOhm !== null);

  return (
    <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
      <Card>
        <CardHeader
          title="Capacity Fade & Battery Health Trend"
          sub={`Observed health & usable capacity across ${rows.length} valid discharge cycles`}
        />
        <div className="h-[265px] p-3">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={rows} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
              <CartesianGrid stroke="#EAEAEA" vertical={false} />
              <XAxis dataKey="cycle_idx" tick={AXIS} />
              <YAxis yAxisId="soh" domain={[40, 105]} tick={AXIS} width={40} tickFormatter={(v) => `${v}%`} />
              <YAxis yAxisId="cap" orientation="right" domain={[0.5, 2.2]} tick={AXIS} width={44} tickFormatter={(v) => `${fmt(Number(v), 1)}`} />
              <ReferenceLine yAxisId="soh" y={80} stroke="#D9695F" strokeDasharray="4 4" label={{ value: "80% End-of-Life", position: "insideBottomLeft", style: { ...AXIS, fill: "#9F2F2D" } }} />
              {selectedCycle ? (
                <ReferenceLine yAxisId="soh" x={selectedCycle} stroke="#1F6C9F" strokeWidth={2} label={{ value: `Cycle ${selectedCycle}`, position: "top", style: { ...AXIS, fill: "#1F6C9F", fontWeight: 600 } }} />
              ) : null}
              <Tooltip contentStyle={TIP} labelFormatter={(c) => `Cycle ${c}`} />
              <Legend verticalAlign="top" height={28} iconType="plainline" wrapperStyle={{ fontSize: 12 }} />
              <Line yAxisId="soh" type="monotone" dataKey="soh_initial_pct" name="Health vs. Initial (%)" stroke="#111111" strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line yAxisId="soh" type="monotone" dataKey="soh_nominal_pct" name="Health vs. Rated Spec (%)" stroke="#6B9B76" strokeWidth={1.8} strokeDasharray="4 3" dot={false} isAnimationActive={false} />
              <Line yAxisId="cap" type="monotone" dataKey="capacity_Ah" name="Usable Capacity (Ah)" stroke="#1F6C9F" strokeWidth={1.6} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>

      <Card>
        <CardHeader
          title="Internal Resistance & Efficiency Over Life"
          sub={hasImp ? "Electrolyte (Re), charge-transfer resistance (Rct), and round-trip energy efficiency" : "No valid impedance test readings available for this cell"}
        />
        <div className="h-[265px] p-3">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={rows} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
              <CartesianGrid stroke="#EAEAEA" vertical={false} />
              <XAxis dataKey="cycle_idx" tick={AXIS} />
              <YAxis yAxisId="r" tick={AXIS} width={44} tickFormatter={(v) => `${fmt(Number(v), 0)}`} />
              <YAxis yAxisId="eff" orientation="right" domain={[60, 105]} tick={AXIS} width={40} tickFormatter={(v) => `${v}%`} />
              {selectedCycle ? (
                <ReferenceLine yAxisId="r" x={selectedCycle} stroke="#1F6C9F" strokeWidth={2} />
              ) : null}
              <Tooltip contentStyle={TIP} labelFormatter={(c) => `Cycle ${c}`} />
              <Legend verticalAlign="top" height={28} iconType="plainline" wrapperStyle={{ fontSize: 12 }} />
              <Line yAxisId="r" type="monotone" dataKey="re_mOhm" name="Electrolyte Resistance (mΩ)" stroke="#C9962B" strokeWidth={2} dot={false} connectNulls={false} isAnimationActive={false} />
              <Line yAxisId="r" type="monotone" dataKey="rct_mOhm" name="Charge-Transfer Resistance (mΩ)" stroke="#D9695F" strokeWidth={2} dot={false} connectNulls={false} isAnimationActive={false} />
              <Line yAxisId="eff" type="monotone" dataKey="energy_efficiency_pct" name="Energy Efficiency (%)" stroke="#1F6C9F" strokeWidth={1.6} strokeDasharray="4 3" dot={false} connectNulls={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </div>
  );
}
