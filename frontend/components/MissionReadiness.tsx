"use client";

import { useState } from "react";
import { AlertCircle, CheckCircle2, ShieldAlert, ShieldCheck } from "lucide-react";
import type { BatteryOverviewResponse, PredictionResponse } from "@/lib/types";
import { TONE_CLASSES, cx, fmt, resolveEffectiveSoh, type Tone } from "@/lib/ui";
import { Badge, Card, CardHeader, Dot, Meter } from "./primitives";

export type DutyProfileId = "light" | "standard" | "heavy";

export interface DutyProfile {
  id: DutyProfileId;
  label: string;
  targetMin: number;
  avgW: number;
  peakW: number;
  requiredWh: number;
  summary: string;
}

export const DUTY_PROFILES: DutyProfile[] = [
  {
    id: "light",
    label: "Light Duty (1 A)",
    targetMin: 30,
    avgW: 3.5,
    peakW: 4.5,
    requiredWh: 1.75,
    summary: "1 A steady baseline load (30 min \u00b7 3.5 W avg / 4.5 W peak)",
  },
  {
    id: "standard",
    label: "Standard Duty (2 A)",
    targetMin: 30,
    avgW: 7.0,
    peakW: 8.5,
    requiredWh: 3.5,
    summary: "2 A nominal discharge load (30 min \u00b7 7.0 W avg / 8.5 W peak)",
  },
  {
    id: "heavy",
    label: "Heavy Load (4 A)",
    targetMin: 15,
    avgW: 14.0,
    peakW: 16.0,
    requiredWh: 3.5,
    summary: "4 A high-rate load (15 min \u00b7 14.0 W avg / 16.0 W peak)",
  },
];

export interface ProfileEvaluation {
  verdict: "READY" | "REVIEW REQUIRED" | "NO-GO";
  tone: Tone;
  marginPct: number;
  energyMarginPct: number;
  estMinutes: number;
  usableWh: number;
  measuredPowerW: number;
  limitingFactor: string;
  explanation: string;
}

export function evaluateDutyProfile(
  profile: DutyProfile,
  overview: BatteryOverviewResponse,
  pred: PredictionResponse,
): ProfileEvaluation {
  const usableWh = overview.calculated_kpis.total_discharge_energy_Wh ?? 0;
  const opPower = pred.operational_forecast.available
    ? (pred.operational_forecast.power?.predicted_W ?? null)
    : null;
  const meanPower = overview.calculated_kpis.mean_cycle_power_W ?? 0;
  const measuredPowerW = opPower ?? meanPower;
  const sohInitial = overview.calculated_kpis.soh_initial_pct;
  const sohNominal = overview.calculated_kpis.soh_nominal_pct;
  const { value: effectiveSohPct, usesRatedBaseline: hasLowInitBaseline } = resolveEffectiveSoh(
    sohInitial,
    sohNominal,
  );
  const maxTemp = overview.direct_measurements.max_cycle_temp_degC;
  const ambientTemp = overview.direct_measurements.ambient_temperature_degC;
  const qc = overview.quality_and_censoring;
  const maint = pred.maintenance.status;
  const earlyCutoffs = qc.early_voltage_cutoffs ?? 0;

  const rawEnergyMargin = usableWh > 0 ? ((usableWh - profile.requiredWh) / usableWh) * 100 : -100;
  const energyMarginPct = Math.round(rawEnergyMargin);
  const clampedMargin = Math.max(0, Math.min(100, energyMarginPct));
  const estMinutes = usableWh > 0 ? Math.round((usableWh / profile.avgW) * 60) : 0;

  // Hard disqualifiers (NO-GO)
  if (qc.is_crashed_cohort) {
    return {
      verdict: "NO-GO",
      tone: "coral",
      marginPct: 0,
      energyMarginPct: 0,
      estMinutes: 0,
      usableWh,
      measuredPowerW,
      limitingFactor: "Testbed software crash cohort \u2014 historical sensor & impedance records compromised",
      explanation: `${profile.label} cannot be cleared because this cell belongs to the quarantined testbed crash cohort.`,
    };
  }

  if (usableWh < profile.requiredWh) {
    return {
      verdict: "NO-GO",
      tone: "coral",
      marginPct: 0,
      energyMarginPct,
      estMinutes,
      usableWh,
      measuredPowerW,
      limitingFactor: `Insufficient cycle energy: ${fmt(usableWh, 2)} Wh usable vs. ${fmt(profile.requiredWh, 2)} Wh needed`,
      explanation: `${profile.label} requires ${fmt(profile.requiredWh, 2)} Wh; only ${fmt(usableWh, 2)} Wh is deliverable (${estMinutes} min estimated).`,
    };
  }

  if (maxTemp !== null && maxTemp >= 55) {
    return {
      verdict: "NO-GO",
      tone: "coral",
      marginPct: clampedMargin,
      energyMarginPct,
      estMinutes,
      usableWh,
      measuredPowerW,
      limitingFactor: `Thermal safety ceiling exceeded (${fmt(maxTemp, 1)} \u00b0C peak vs. 55.0 \u00b0C limit)`,
      explanation: `${profile.label} is blocked because peak cell temperature reached ${fmt(maxTemp, 1)} \u00b0C.`,
    };
  }

  if (maint === "Engineering Review Required" || pred.readiness.readiness_status === "Not Ready") {
    return {
      verdict: "NO-GO",
      tone: "coral",
      marginPct: clampedMargin,
      energyMarginPct,
      estMinutes,
      usableWh,
      measuredPowerW,
      limitingFactor: pred.maintenance.detected_issue || "Critical battery health or resistance limit crossed",
      explanation: `Cell fails health eligibility (${fmt(effectiveSohPct, 1)}% health; engineering review required before load deployment).`,
    };
  }

  if (profile.id === "heavy" && earlyCutoffs > 0) {
    return {
      verdict: "NO-GO",
      tone: "coral",
      marginPct: clampedMargin,
      energyMarginPct,
      estMinutes,
      usableWh,
      measuredPowerW,
      limitingFactor: `${earlyCutoffs} recorded high-load voltage collapse cutoff(s) at low temperature`,
      explanation: `Not eligible for ${profile.label}: cell exhibited under-voltage trip events under high current draw.`,
    };
  }

  if (measuredPowerW > 0 && measuredPowerW < profile.avgW * 0.7) {
    return {
      verdict: "NO-GO",
      tone: "coral",
      marginPct: clampedMargin,
      energyMarginPct,
      estMinutes,
      usableWh,
      measuredPowerW,
      limitingFactor: `Tested output (${fmt(measuredPowerW, 1)} W) is below ${profile.label} demand (${fmt(profile.avgW, 1)} W avg / ${fmt(profile.peakW, 1)} W peak)`,
      explanation: `${profile.label} requires ${fmt(profile.avgW, 1)} W continuous output; this cell was only validated near ${fmt(measuredPowerW, 1)} W.`,
    };
  }

  // Caution / Review Required gates
  if (clampedMargin < 25) {
    return {
      verdict: "REVIEW REQUIRED",
      tone: "amber",
      marginPct: clampedMargin,
      energyMarginPct,
      estMinutes,
      usableWh,
      measuredPowerW,
      limitingFactor: `Low reserve margin (${clampedMargin}% vs. 25% READY threshold)`,
      explanation: `${profile.summary} leaves ${clampedMargin}% energy reserve (${estMinutes} min); review required before deployment.`,
    };
  }

  if (measuredPowerW > 0 && measuredPowerW < profile.avgW * 0.9) {
    return {
      verdict: "REVIEW REQUIRED",
      tone: "amber",
      marginPct: clampedMargin,
      energyMarginPct,
      estMinutes,
      usableWh,
      measuredPowerW,
      limitingFactor: `Tested power (${fmt(measuredPowerW, 1)} W) trails nominal ${fmt(profile.avgW, 1)} W profile demand`,
      explanation: `${profile.summary} leaves ${clampedMargin}% energy reserve, but high-rate power capability should be bench-verified first.`,
    };
  }

  if (maxTemp !== null && maxTemp >= 45) {
    return {
      verdict: "REVIEW REQUIRED",
      tone: "amber",
      marginPct: clampedMargin,
      energyMarginPct,
      estMinutes,
      usableWh,
      measuredPowerW,
      limitingFactor: `Elevated cycle peak temperature (${fmt(maxTemp, 1)} \u00b0C vs. 45.0 \u00b0C advisory)`,
      explanation: `${profile.summary} leaves ${clampedMargin}% energy reserve (${estMinutes} min), but elevated surface heating requires thermal monitoring.`,
    };
  }

  if (ambientTemp !== null && ambientTemp <= 10) {
    return {
      verdict: "REVIEW REQUIRED",
      tone: "amber",
      marginPct: clampedMargin,
      energyMarginPct,
      estMinutes,
      usableWh,
      measuredPowerW,
      limitingFactor: `Cold-chamber regime (${fmt(ambientTemp, 0)} \u00b0C) \u2014 pre-warm above 15 \u00b0C to limit voltage sag`,
      explanation: `${profile.summary} has ${clampedMargin}% energy reserve (${estMinutes} min), but low ambient temperature increases internal resistance.`,
    };
  }

  if (hasLowInitBaseline && (sohNominal === null || sohNominal < 80)) {
    return {
      verdict: "REVIEW REQUIRED",
      tone: "amber",
      marginPct: clampedMargin,
      energyMarginPct,
      estMinutes,
      usableWh,
      measuredPowerW,
      limitingFactor: `Unconditioned initial baseline (${fmt(sohNominal, 1)}% of 2.0 Ah rated spec vs. ${fmt(sohInitial, 1)}% raw initial)`,
      explanation: `${profile.summary} has ${clampedMargin}% energy reserve, but rated capacity (${fmt(sohNominal, 1)}% of 2.0 Ah) requires bench verification.`,
    };
  }

  if (maint === "Inspection Recommended" || maint === "Monitoring Required") {
    return {
      verdict: "REVIEW REQUIRED",
      tone: "amber",
      marginPct: clampedMargin,
      energyMarginPct,
      estMinutes,
      usableWh,
      measuredPowerW,
      limitingFactor: pred.maintenance.detected_issue,
      explanation: `${profile.summary} leaves ${clampedMargin}% energy reserve (${estMinutes} min); review required due to cell condition.`,
    };
  }

  return {
    verdict: "READY",
    tone: "sage",
    marginPct: clampedMargin,
    energyMarginPct,
    estMinutes,
    usableWh,
    measuredPowerW,
    limitingFactor: `Energy reserve ${clampedMargin}% (${fmt(usableWh, 2)} Wh usable vs. ${fmt(profile.requiredWh, 2)} Wh required)`,
    explanation: `${profile.summary} is eligible within limits with ${clampedMargin}% energy reserve.`,
  };
}

export function MissionReadiness({
  overview,
  pred,
}: {
  overview: BatteryOverviewResponse | null;
  pred: PredictionResponse | null;
}) {
  const [selectedId, setSelectedId] = useState<DutyProfileId>("standard");

  if (!overview || !pred) {
    return <div className="card h-[310px] animate-pulseDot" aria-hidden />;
  }

  const evals = DUTY_PROFILES.map((p) => ({
    profile: p,
    eval: evaluateDutyProfile(p, overview, pred),
  }));
  const active = evals.find((x) => x.profile.id === selectedId) ?? evals[1];
  const { profile, eval: res } = active;
  const cls = TONE_CLASSES[res.tone];
  const reserveCaption = overview.quality_and_censoring.is_crashed_cohort
    ? "Quarantined (unverified)"
    : res.energyMarginPct < 0
    ? `${Math.abs(res.energyMarginPct)}% energy deficit`
    : `${res.marginPct}% reserve margin`;

  return (
    <Card className="flex flex-col">
      <CardHeader
        title="Mission / Load Eligibility"
        sub="Evaluated directly from recorded cell energy (Wh), power capability, health status, temperature, and cutoff history"
        right={
          <Badge tone={res.tone} className="gap-1 px-2.5 py-1 text-xs font-semibold">
            {res.tone === "sage" ? <ShieldCheck size={13} aria-hidden /> : <ShieldAlert size={13} aria-hidden />}
            {res.verdict}
          </Badge>
        }
      />

      <div className="flex flex-1 flex-col gap-3.5 p-4 text-xs">
        <div role="group" aria-label="Operating duty profile" className="flex flex-wrap gap-2">
          {evals.map(({ profile: p, eval: ev }) => {
            const isActive = p.id === profile.id;
            return (
              <button
                key={p.id}
                type="button"
                aria-pressed={isActive}
                onClick={() => setSelectedId(p.id)}
                className={cx(
                  "inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium transition",
                  isActive ? "border-ink bg-ink text-white" : "border-line bg-surface text-ink-2 hover:bg-canvas",
                )}
              >
                <Dot tone={ev.tone} />
                {p.label}
              </button>
            );
          })}
        </div>

        <div>
          <div className="mb-1.5 flex items-baseline justify-between">
            <span className="eyebrow !text-[10.5px]">Safe Energy Reserve Margin</span>
            <span className={cx("num text-xl font-semibold", cls.fg)}>{res.marginPct}%</span>
          </div>
          <Meter value={res.marginPct} tone={res.tone} tick={25} label="Energy reserve margin" />
          <div className="mt-1 flex justify-between text-[10.5px] text-ink-faint">
            <span>0%</span>
            <span>25% READY threshold</span>
            <span>100%</span>
          </div>
        </div>

        <div className={cx("flex items-start gap-2.5 rounded-[8px] border px-3 py-2.5", cls.bg, cls.line, cls.fg)}>
          {res.tone === "sage" ? (
            <CheckCircle2 size={15} className="mt-0.5 shrink-0" aria-hidden />
          ) : (
            <AlertCircle size={15} className="mt-0.5 shrink-0" aria-hidden />
          )}
          <div>
            <div className="eyebrow !text-[10px] opacity-85">Limiting Factor</div>
            <p className="mt-0.5 text-xs font-medium">{res.limitingFactor}</p>
          </div>
        </div>

        <div className="grid grid-cols-3 gap-2.5">
          <div className="rounded-[8px] border border-line bg-canvas px-3 py-2.5">
            <div className="eyebrow !text-[10px]">Est. Runtime</div>
            <div className="num mt-0.5 text-lg font-semibold text-ink">{res.estMinutes} min</div>
            <div className="num text-[10.5px] text-ink-mute">{fmt(profile.requiredWh, 2)} Wh needed</div>
          </div>
          <div className="rounded-[8px] border border-line bg-canvas px-3 py-2.5">
            <div className="eyebrow !text-[10px]">Usable Energy</div>
            <div className="num mt-0.5 text-lg font-semibold text-ink">{fmt(res.usableWh, 2)} Wh</div>
            <div className="num text-[10.5px] text-ink-mute">{reserveCaption}</div>
          </div>
          <div className="rounded-[8px] border border-line bg-canvas px-3 py-2.5">
            <div className="eyebrow !text-[10px]">Power vs. Demand</div>
            <div className="num mt-0.5 text-lg font-semibold text-ink">
              {fmt(res.measuredPowerW, 1)} / {fmt(profile.avgW, 1)} W
            </div>
            <div className="num text-[10.5px] text-ink-mute">Cycle output vs. profile</div>
          </div>
        </div>

        <p className="text-[11.5px] leading-relaxed text-ink-mute">{res.explanation}</p>
      </div>
    </Card>
  );
}