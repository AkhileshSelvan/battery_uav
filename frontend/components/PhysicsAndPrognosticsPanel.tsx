"use client";

import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { BatteryPhysicsResponse } from "@/lib/types";
import { fmt } from "@/lib/ui";
import { Badge, Card, CardHeader } from "./primitives";

const AXIS = { fontSize: 11, fill: "#787774" };
const TIP = { border: "1px solid #EAEAEA", borderRadius: 8, fontSize: 12, boxShadow: "none" };

export function PhysicsAndPrognosticsPanel({ physics }: { physics: BatteryPhysicsResponse | null }) {
  if (!physics) {
    return (
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-4">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="card h-[120px] animate-pulseDot" aria-hidden />
        ))}
      </div>
    );
  }

  if (!physics.available || !physics.ecm_ekf || !physics.particle_filter_rul) {
    return (
      <Card className="p-4">
        <div className="flex items-center justify-between">
          <span className="eyebrow">2RC-ECM · EKF SoC/SoP · Particle Filter RUL</span>
          <Badge tone="amber">Withheld</Badge>
        </div>
        <p className="mt-2 text-xs text-coral-fg">{physics.reason ?? "Physics estimation unavailable for this cell."}</p>
      </Card>
    );
  }

  const ekf = physics.ecm_ekf;
  const pf = physics.particle_filter_rul;
  const driftTone = ekf.coulomb_drift_detected ? "coral" : "sage";

  const chartData = pf.projected_soh_horizons.map((pt) => ({
    horizon: `+${pt.horizon_cycles}c`,
    target_cycle: pt.target_cycle_idx,
    median: pt.median_soh_pct,
    band: [pt.p05_soh_pct, pt.p95_soh_pct] as [number, number],
    p05: pt.p05_soh_pct,
    p95: pt.p95_soh_pct,
  }));

  return (
    <section className="flex flex-col gap-3">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Card className="p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="eyebrow">EKF Closed-Loop SoC</span>
            <Badge tone="neutral">2RC-ECM</Badge>
          </div>
          <div className="mt-2 flex items-baseline gap-1.5">
            <span className="num text-[28px] font-semibold leading-none text-ink">{fmt(ekf.soc_ekf_mid_pct, 1)}</span>
            <span className="text-sm text-ink-mute">%</span>
            <span className="num ml-auto text-xs text-ink-mute">±{fmt(ekf.ekf_soc_std_pct, 1)}%</span>
          </div>
          <p className="num mt-1.5 text-[11px] text-ink-mute">
            Mean |V innov|: <b className="text-ink">{fmt(ekf.mean_abs_innovation_mV, 1)} mV</b> · End SoC {fmt(ekf.soc_ekf_end_pct, 1)}%
          </p>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="eyebrow">Coulomb Drift Check</span>
            <Badge tone={driftTone}>{ekf.coulomb_drift_detected ? "Drift Fault" : "Aligned"}</Badge>
          </div>
          <div className="mt-2 flex items-baseline gap-1.5">
            <span className="num text-[28px] font-semibold leading-none text-ink">{fmt(ekf.max_abs_coulomb_drift_pct, 2)}</span>
            <span className="text-sm text-ink-mute">%</span>
            <span className="ml-auto text-xs text-ink-mute">max |EKF−CC|</span>
          </div>
          <p className="num mt-1.5 text-[11px] text-ink-mute">
            End CC: <b className="text-ink">{fmt(ekf.soc_coulomb_end_pct, 1)}%</b> · Limit <b className="text-ink">12.0%</b>
          </p>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="eyebrow">State of Power (10s SoP)</span>
            <Badge tone="neutral">Peak Limit</Badge>
          </div>
          <div className="mt-2 flex items-baseline gap-1.5">
            <span className="num text-[28px] font-semibold leading-none text-ink">{fmt(ekf.sop_discharge_mid_w, 1)}</span>
            <span className="text-sm text-ink-mute">W</span>
            <span className="num ml-auto text-xs text-ink-mute">Imax {fmt(ekf.sop_max_discharge_a, 2)} A</span>
          </div>
          <p className="num mt-1.5 text-[11px] text-ink-mute">
            Charge SoP: <b className="text-ink">{fmt(ekf.sop_charge_mid_w, 1)} W</b> (2RC-ECM constrained)
          </p>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="eyebrow">Hybrid Physics-NN SoH</span>
            <Badge tone="neutral">1D-TCN</Badge>
          </div>
          <div className="mt-2 flex items-baseline gap-1.5">
            <span className="num text-[28px] font-semibold leading-none text-ink">
              {physics.hybrid_soh_nn_pct !== null && physics.hybrid_soh_nn_pct !== undefined
                ? fmt(physics.hybrid_soh_nn_pct, 1)
                : "—"}
            </span>
            <span className="text-sm text-ink-mute">%</span>
            <span className="ml-auto text-xs text-ink-mute">Cycle {physics.cycle_idx}</span>
          </div>
          <p className="mt-1.5 text-[11px] text-ink-mute">
            Derived from Rdc = ΔV/ΔI, CC charge duration, dV/dt & ΔT
          </p>
        </Card>
      </div>

      <Card>
        <CardHeader
          title={`Particle Filter Bayesian RUL Projection · ${pf.n_particles} Particles`}
          sub={`Sequential cycle-by-cycle Monte Carlo projection to ${fmt(pf.eol_threshold_pct, 0)}% SoH retirement threshold`}
          right={
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone={pf.rul_median_cycles <= 20 ? "coral" : pf.rul_median_cycles <= 50 ? "amber" : "sage"}>
                Median RUL: {fmt(pf.rul_median_cycles, 0)} cycles
              </Badge>
              <Badge tone="neutral">
                90% CI: {fmt(pf.rul_lower_p05_cycles, 0)}–{fmt(pf.rul_upper_p95_cycles, 0)} cyc
              </Badge>
            </div>
          }
        />
        <div className="grid grid-cols-1 gap-4 p-4 lg:grid-cols-[280px_1fr]">
          <div className="flex flex-col justify-between gap-2 rounded-[8px] border border-line bg-canvas/60 p-3.5 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-ink-mute">Current Cycle</span>
              <span className="num font-semibold text-ink">{pf.current_cycle_idx}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-ink-mute">Median RUL</span>
              <span className="num font-semibold text-ink">{fmt(pf.rul_median_cycles, 1)} cycles</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-ink-mute">Mean RUL</span>
              <span className="num font-semibold text-ink">{fmt(pf.rul_mean_cycles, 1)} cycles</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-ink-mute">Credible Band (p05–p95)</span>
              <span className="num font-semibold text-ink">
                {fmt(pf.rul_lower_p05_cycles, 0)} – {fmt(pf.rul_upper_p95_cycles, 0)}
              </span>
            </div>
            <div className="flex items-center justify-between border-t border-line pt-2">
              <span className="text-ink-mute">P(EoL ≤ 50 cycles)</span>
              <span className="num font-semibold text-ink">{fmt(pf.eol_within_50_cycles_prob * 100, 1)}%</span>
            </div>
          </div>

          <div className="h-[200px]">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={chartData} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
                <CartesianGrid stroke="#EAEAEA" vertical={false} />
                <XAxis dataKey="horizon" tick={AXIS} />
                <YAxis domain={[55, 105]} tick={AXIS} width={42} tickFormatter={(v) => `${v}%`} />
                <ReferenceLine
                  y={pf.eol_threshold_pct}
                  stroke="#D9695F"
                  strokeDasharray="4 4"
                  label={{ value: `${pf.eol_threshold_pct}% EoL`, position: "insideBottomLeft", style: { ...AXIS, fill: "#9F2F2D" } }}
                />
                <Tooltip contentStyle={TIP} />
                <Area type="monotone" dataKey="band" name="90% Particle Band (p05–p95)" fill="#1F6C9F" fillOpacity={0.14} stroke="none" isAnimationActive={false} />
                <Line type="monotone" dataKey="p95" name="p95 Upper (%)" stroke="#1F6C9F" strokeDasharray="3 3" strokeWidth={1} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="p05" name="p05 Lower (%)" stroke="#1F6C9F" strokeDasharray="3 3" strokeWidth={1} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="median" name="Median Projected SoH (%)" stroke="#111111" strokeWidth={2.2} dot={{ r: 3 }} isAnimationActive={false} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </Card>
    </section>
  );
}
