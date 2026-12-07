"use client";

import { humanizeFeature } from "@/lib/labels";
import type { PredictionResponse, ShapExplanation } from "@/lib/types";
import { fmt } from "@/lib/ui";
import { Badge, Card } from "./primitives";

function ForecastDrivers({ shap }: { shap?: ShapExplanation }) {
  if (!shap?.top_factors?.length) return null;
  const maxAbs = Math.max(1e-6, ...shap.top_factors.map((f) => Math.abs(f.shap_contribution)));
  return (
    <div className="mt-2.5 space-y-1.5 border-t border-line pt-2.5">
      <div className="eyebrow !text-[10px]">Key Drivers (Baseline {fmt(shap.base_value, 2)})</div>
      {shap.top_factors.slice(0, 4).map((f) => {
        const w = Math.min(100, (Math.abs(f.shap_contribution) / maxAbs) * 100);
        const pos = f.shap_contribution >= 0;
        const label = humanizeFeature(f.feature);
        return (
          <div key={f.feature} className="grid grid-cols-[1fr_72px] items-center gap-2 text-[11px]">
            <div className="truncate text-ink-2" title={`${label}: ${fmt(f.feature_value, 2)}`}>
              {label} <span className="num text-ink-faint">({fmt(f.feature_value, 2)})</span>
            </div>
            <div className="flex items-center justify-end gap-1.5">
              <div className="h-1.5 w-10 overflow-hidden rounded-full bg-canvas">
                <div className={`h-full rounded-full ${pos ? "bg-sage" : "bg-coral"}`} style={{ width: `${w}%` }} />
              </div>
              <span className={`num w-10 text-right font-medium ${pos ? "text-sage-fg" : "text-coral-fg"}`}>
                {pos ? "+" : ""}{fmt(f.shap_contribution, 2)}
              </span>
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function HealthForecastGrid({ pred }: { pred: PredictionResponse | null }) {
  if (!pred) {
    return (
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
        {[0, 1, 2].map((i) => (
          <div key={i} className="card h-[220px] animate-pulseDot" aria-hidden />
        ))}
      </div>
    );
  }
  const { soh_forecast: soh, capacity_forecast: cap, rul_forecast: rul } = pred;

  return (
    <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
      <Card className="flex flex-col justify-between p-4">
        <div>
          <div className="flex items-center justify-between">
            <span className="eyebrow">Future Battery Health</span>
            <Badge tone="neutral">Forecast</Badge>
          </div>
          {soh.available ? (
            <>
              <div className="mt-2 flex items-baseline gap-1.5">
                <span className="num text-[32px] font-semibold leading-none text-ink">{fmt(soh.predicted_soh_pct, 1)}</span>
                <span className="text-sm text-ink-mute">%</span>
                <span className="ml-auto text-xs text-ink-mute">in +{soh.horizon_cycles} cycles</span>
              </div>
              <p className="num mt-1.5 text-xs text-ink-mute">
                90% expected range: <b className="text-ink">{fmt(soh.lower_bound, 1)}% – {fmt(soh.upper_bound, 1)}%</b>
              </p>
              <ForecastDrivers shap={soh.shap_explanation} />
            </>
          ) : (
            <p className="mt-3 text-xs text-coral-fg">{soh.reason}</p>
          )}
        </div>
      </Card>

      <Card className="flex flex-col justify-between p-4">
        <div>
          <div className="flex items-center justify-between">
            <span className="eyebrow">Future Usable Capacity</span>
            <Badge tone="neutral">Forecast</Badge>
          </div>
          {cap.available ? (
            <>
              <div className="mt-2 flex items-baseline gap-1.5">
                <span className="num text-[32px] font-semibold leading-none text-ink">{fmt(cap.predicted_capacity_Ah, 3)}</span>
                <span className="text-sm text-ink-mute">Ah</span>
                <span className="ml-auto text-xs text-ink-mute">in +{cap.horizon_cycles} cycles</span>
              </div>
              <p className="num mt-1.5 text-xs text-ink-mute">
                90% expected range: <b className="text-ink">{fmt(cap.lower_bound, 3)} – {fmt(cap.upper_bound, 3)} Ah</b>
              </p>
              <ForecastDrivers shap={cap.shap_explanation} />
            </>
          ) : (
            <p className="mt-3 text-xs text-coral-fg">{cap.reason}</p>
          )}
        </div>
      </Card>

      <Card className="flex flex-col justify-between p-4">
        <div>
          <div className="flex items-center justify-between">
            <span className="eyebrow">Remaining Useful Life</span>
            <Badge tone={rul.is_censored ? "amber" : "neutral"}>Forecast</Badge>
          </div>
          {rul.available ? (
            <>
              <div className="mt-2 flex items-baseline gap-1.5">
                <span className="num text-[32px] font-semibold leading-none text-ink">{fmt(rul.predicted_rul_cycles, 0)}</span>
                <span className="text-sm text-ink-mute">cycles</span>
                <span className="ml-auto text-xs text-ink-mute">to {fmt(rul.eol_threshold_pct, 0)}% end-of-life</span>
              </div>
              <p className="num mt-1.5 text-xs text-ink-mute">
                90% expected range: <b className="text-ink">{fmt(rul.lower_bound, 0)} – {fmt(rul.upper_bound, 0)} cycles</b>
              </p>
              {rul.already_at_eol ? (
                <p className="mt-2 text-xs text-amber-fg">{rul.reason}</p>
              ) : (
                <ForecastDrivers shap={rul.shap_explanation} />
              )}
            </>
          ) : (
            <p className="mt-3 text-xs text-coral-fg">{rul.reason}</p>
          )}
        </div>
      </Card>
    </div>
  );
}
