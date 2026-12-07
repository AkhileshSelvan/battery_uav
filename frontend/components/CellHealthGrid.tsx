"use client";

import type { BatteryListItem } from "@/lib/types";
import { TONE_CLASSES, cx, fmt, resolveEffectiveSoh, type Tone } from "@/lib/ui";
import { Card, CardHeader, Dot } from "./primitives";

export function classifyCellHealth(b: BatteryListItem): { tone: Tone; label: "Safe" | "Medium" | "Unsafe" } {
  if (b.is_crashed_cohort) {
    return { tone: "coral", label: "Unsafe" };
  }
  const { value: soh } = resolveEffectiveSoh(b.latest_soh_initial_pct, b.latest_soh_nominal_pct);
  if (soh === null || soh === undefined) {
    return { tone: "neutral", label: "Medium" };
  }
  if (soh >= 85) {
    return { tone: "sage", label: "Safe" };
  }
  if (soh >= 75) {
    return { tone: "amber", label: "Medium" };
  }
  return { tone: "coral", label: "Unsafe" };
}

export function CellHealthGrid({
  batteries,
  selectedId,
  onSelect,
}: {
  batteries: BatteryListItem[];
  selectedId: string;
  onSelect: (batteryId: string) => void;
}) {
  if (!batteries.length) {
    return <div className="card h-[240px] animate-pulseDot" aria-hidden />;
  }

  return (
    <Card>
      <CardHeader
        title={`Battery Cell Health Matrix (${batteries.length} Cells)`}
        sub="Safety Tiers — Safe ≥ 85% Health · Medium 75–85% Health · Unsafe < 75% Health or Testbed Crash · Click any cell to inspect"
        right={
          <div className="flex flex-wrap items-center gap-3 text-[11px] font-medium text-ink-2">
            <span className="inline-flex items-center gap-1.5">
              <Dot tone="sage" /> Safe (≥85%)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <Dot tone="amber" /> Medium (75–85%)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <Dot tone="coral" /> Unsafe (&lt;75% / Crash)
            </span>
          </div>
        }
      />
      <div className="grid grid-cols-2 gap-2 p-3 sm:grid-cols-4 md:grid-cols-6 xl:grid-cols-9">
        {batteries.map((b) => {
          const { tone, label } = classifyCellHealth(b);
          const { value: effectiveSoh, usesRatedBaseline } = resolveEffectiveSoh(
            b.latest_soh_initial_pct,
            b.latest_soh_nominal_pct,
          );
          const cls = TONE_CLASSES[tone];
          const isSelected = b.battery_id === selectedId;
          const healthTitle = usesRatedBaseline
            ? `${fmt(effectiveSoh, 1)}% (vs. 2.0 Ah rated; unconditioned initial cycle ${fmt(b.latest_soh_initial_pct, 1)}%)`
            : `${fmt(effectiveSoh, 1)}%`;
          return (
            <button
              key={b.battery_id}
              type="button"
              onClick={() => onSelect(b.battery_id)}
              aria-pressed={isSelected}
              title={`${b.battery_id} · ${label} · Temp ${b.ambient_temperature}°C · Health ${healthTitle} · Cap ${fmt(b.latest_cap_Ah, 2)} Ah`}
              className={cx(
                "flex flex-col justify-between rounded-[8px] border p-2.5 text-left transition-all",
                cls.bg,
                cls.line,
                cls.fg,
                isSelected ? "ring-2 ring-ink ring-offset-1" : "hover:brightness-95",
              )}
            >
              <div className="flex items-center justify-between gap-1">
                <span className="num text-xs font-bold text-ink">{b.battery_id}</span>
                <span className="rounded bg-white/70 px-1 py-0.5 text-[9px] font-semibold uppercase tracking-wide">
                  {b.is_crashed_cohort ? "CRASH" : label}
                </span>
              </div>

              <div className="mt-1.5 flex items-baseline justify-between gap-1">
                <span className="num text-[18px] font-semibold leading-5 text-ink">
                  {effectiveSoh !== null ? `${fmt(effectiveSoh, 1)}%` : "—"}
                  {usesRatedBaseline ? <span className="ml-0.5 text-[9px] font-medium opacity-75">rated</span> : null}
                </span>
                <span className="num text-[10.5px] opacity-85">{b.ambient_temperature}°C</span>
              </div>

              <div className="mt-1 flex items-center justify-between gap-1 border-t border-black/5 pt-1 text-[10px] opacity-85">
                <span className="num">{fmt(b.latest_cap_Ah, 2)} Ah</span>
                <span className="num">{b.latest_re_mOhm !== null ? `${fmt(b.latest_re_mOhm, 0)}mΩ` : `${b.valid_cycles}c`}</span>
              </div>
            </button>
          );
        })}
      </div>
    </Card>
  );
}
