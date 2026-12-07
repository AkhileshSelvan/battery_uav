"use client";

import { useState } from "react";
import { CheckCircle2, Info, Zap } from "lucide-react";
import { humanizePartition } from "@/lib/labels";
import type { BatteryOverviewResponse } from "@/lib/types";
import { fmt } from "@/lib/ui";
import { Badge, Card, CardHeader } from "./primitives";

function KpiTile({
  label,
  tag,
  value,
  unit,
  sub,
}: {
  label: string;
  tag: "Recorded" | "Derived";
  value: string;
  unit?: string;
  sub?: string;
}) {
  return (
    <div className="card px-3.5 py-3">
      <div className="flex items-center justify-between gap-2">
        <span className="eyebrow !text-[10.5px]">{label}</span>
        <span
          className={`rounded-[4px] border px-1.5 py-0.5 text-[9px] font-semibold uppercase tracking-[0.05em] ${
            tag === "Recorded"
              ? "border-line bg-canvas text-ink-mute"
              : "border-sky-fg/25 bg-sky-bg text-sky-fg"
          }`}
        >
          {tag}
        </span>
      </div>
      <div className="mt-1.5 flex items-baseline gap-1">
        <span className="num text-[22px] font-semibold leading-6 text-ink">{value}</span>
        {unit ? <span className="text-xs text-ink-mute">{unit}</span> : null}
      </div>
      {sub ? <p className="num mt-1 truncate text-[11px] text-ink-mute" title={sub}>{sub}</p> : null}
    </div>
  );
}

export function BatteryOverview({ overview }: { overview: BatteryOverviewResponse | null }) {
  const [showAudit, setShowAudit] = useState(false);

  if (!overview) {
    return (
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
        {Array.from({ length: 10 }, (_, i) => (
          <div key={i} className="card h-[92px] animate-pulseDot" aria-hidden />
        ))}
      </div>
    );
  }

  const m = overview.direct_measurements;
  const k = overview.calculated_kpis;
  const q = overview.quality_and_censoring;

  const earlyCutoffs = q.early_voltage_cutoffs ?? 0;
  const partialStops = q.partial_test_stops ?? 0;
  const hasNotes = earlyCutoffs > 0 || partialStops > 0 || q.invalid_eis_fits > 0 || Boolean(q.imp_condition_warning);

  return (
    <section className="flex flex-col gap-3">
      <Card>
        <CardHeader
          title={`Cell Health & Telemetry Summary · ${overview.battery_id}`}
          sub={`${overview.chemistry} · ${humanizePartition(overview.split)} · Chamber Temp ${fmt(m.ambient_temperature_degC, 0)} °C · Cycle ${m.cycle_idx} of ${m.total_valid_cycles}`}
          right={
            <div className="flex flex-wrap items-center gap-1.5">
              {q.is_crashed_cohort ? <Badge tone="coral">Testbed Software Crash Cohort</Badge> : null}
              {q.is_censored ? <Badge tone="amber">Ongoing / Above 80% Limit</Badge> : <Badge tone="sage">End-of-Life Reached (Cycle {q.eol_cycle_idx})</Badge>}
              {earlyCutoffs > 0 ? (
                <Badge tone="amber" className="gap-1">
                  <Zap size={11} aria-hidden />
                  {earlyCutoffs} Early Voltage Cutoff{earlyCutoffs > 1 ? "s" : ""}
                </Badge>
              ) : null}
              {hasNotes ? (
                <button
                  type="button"
                  onClick={() => setShowAudit((v) => !v)}
                  aria-expanded={showAudit}
                  className="inline-flex items-center gap-1 rounded-full border border-line bg-canvas px-2.5 py-0.5 text-[11px] font-medium text-ink-2 transition hover:bg-surface"
                  title="View lab test record handling details"
                >
                  <Info size={12} aria-hidden />
                  Data Verified · Audit
                </button>
              ) : (
                <Badge tone="sage" className="gap-1">
                  <CheckCircle2 size={11} aria-hidden />
                  Data Verified
                </Badge>
              )}
            </div>
          }
        />

        {showAudit && hasNotes ? (
          <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 border-b border-line bg-canvas/70 px-4 py-2 text-xs text-ink-2">
            {earlyCutoffs > 0 ? (
              <span>
                <b className="text-ink">Early Voltage Cutoffs ({earlyCutoffs}):</b> Terminal voltage hit under-voltage limit prematurely (cold/high-load sag); tracked as reliability events separately from long-term chemical health.
              </span>
            ) : null}
            {partialStops > 0 ? (
              <span>
                <b className="text-ink">Partial Lab Stops ({partialStops}):</b> Incomplete test runs stopped mid-discharge cleanly omitted so health trends stay accurate.
              </span>
            ) : null}
            {q.invalid_eis_fits > 0 ? (
              <span>
                <b className="text-ink">Impedance Conditioning ({q.invalid_eis_fits}):</b> Out-of-range testbed circuit fits filtered automatically.
              </span>
            ) : null}
            {q.imp_condition_warning ? (
              <span>
                <b className="text-ink">Thermal Condition:</b> {q.imp_condition_warning}
              </span>
            ) : null}
          </div>
        ) : null}

        <div className="grid grid-cols-2 gap-3 p-4 sm:grid-cols-3 lg:grid-cols-5">
          <KpiTile
            label="Battery Health (vs. Initial)"
            tag="Derived"
            value={fmt(k.soh_initial_pct, 1)}
            unit="%"
            sub={`Loss ${fmt(k.capacity_fade_initial_Ah, 3)} Ah (${fmt(k.capacity_fade_rate_pct_per_cycle, 2)}%/cycle)`}
          />
          <KpiTile
            label="Battery Health (vs. Rated)"
            tag="Derived"
            value={fmt(k.soh_nominal_pct, 1)}
            unit="%"
            sub={`Rated 2.00 Ah · End-of-Life ${fmt(q.documented_eol_Ah, 1)} Ah`}
          />
          <KpiTile
            label="Remaining Capacity"
            tag="Recorded"
            value={fmt(m.capacity_Ah, 3)}
            unit="Ah"
            sub={`Initial capacity ${fmt(m.initial_validated_cap_Ah, 3)} Ah`}
          />
          <KpiTile
            label="Remaining Cycle Charge"
            tag="Derived"
            value={fmt(k.soc_cycle_pct, 1)}
            unit="%"
            sub="Share of cycle capacity left"
          />
          <KpiTile
            label="Terminal Voltage"
            tag="Recorded"
            value={fmt(m.voltage_V, 3)}
            unit="V"
            sub={`Mid-cycle snapshot (Cycle ${m.cycle_idx})`}
          />
          <KpiTile
            label="Load Current"
            tag="Recorded"
            value={fmt(m.current_A, 3)}
            unit="A"
            sub="Negative indicates discharging"
          />
          <KpiTile
            label="Instantaneous Power"
            tag="Derived"
            value={fmt(k.actual_power_W, 2)}
            unit="W"
            sub={`Cycle avg ${fmt(k.mean_cycle_power_W, 2)} W · ${fmt(k.total_discharge_energy_Wh, 2)} Wh`}
          />
          <KpiTile
            label="Cell Surface Temp"
            tag="Recorded"
            value={fmt(m.temperature_degC, 1)}
            unit="°C"
            sub={`Cycle peak ${fmt(m.max_cycle_temp_degC, 1)} °C`}
          />
          <KpiTile
            label="Internal Resistance (Re / Rct)"
            tag="Recorded"
            value={`${fmt(m.re_mOhm, 1)} / ${fmt(m.rct_mOhm, 1)}`}
            unit="mΩ"
            sub={`Growth +${fmt(k.re_growth_pct, 1)}% / +${fmt(k.rct_growth_pct, 1)}% (@ ${fmt(m.imp_ambient_temp_c, 0)}°C)`}
          />
          <KpiTile
            label="Charge / Energy Efficiency"
            tag="Derived"
            value={k.coulombic_efficiency_pct !== null ? `${fmt(k.coulombic_efficiency_pct, 1)} / ${fmt(k.energy_efficiency_pct, 1)}` : "—"}
            unit={k.coulombic_efficiency_pct !== null ? "%" : undefined}
            sub={k.efficiency_note ?? `Prior charge input ${fmt(k.prior_charge_energy_Wh, 2)} Wh`}
          />
        </div>
      </Card>
    </section>
  );
}
