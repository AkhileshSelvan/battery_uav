"use client";

import { Wrench } from "lucide-react";
import type { PredictionResponse } from "@/lib/types";
import { maintenanceTone } from "@/lib/ui";
import { Badge, Card, CardHeader } from "./primitives";

export function MaintenancePanel({ pred }: { pred: PredictionResponse | null }) {
  if (!pred) {
    return <div className="card h-[310px] animate-pulseDot" aria-hidden />;
  }

  const { maintenance: m } = pred;
  const mTone = maintenanceTone(m.status);

  return (
    <Card className="flex flex-col">
      <CardHeader
        title="Predictive Maintenance Advisory"
        sub="Rule-backed guidance from recorded health, fade rate, temperature, and internal resistance"
        right={<Badge tone={mTone}>{m.status}</Badge>}
      />
      <div className="flex flex-1 flex-col justify-between gap-3 p-4 text-xs">
        <div className="rounded-[8px] border border-line bg-canvas/55 p-3.5">
          <div className="flex items-center justify-between gap-2">
            <span className="eyebrow !text-[10px] flex items-center gap-1">
              <Wrench size={11} aria-hidden /> Primary Condition
            </span>
            {m.inspection_required ? <Badge tone="amber">Inspection Required</Badge> : <Badge tone="sage">Routine Monitoring</Badge>}
          </div>
          <p className="mt-1.5 text-[13.5px] font-semibold text-ink">{m.detected_issue}</p>
          <p className="mt-1 leading-relaxed text-ink-2">{m.why_it_matters}</p>
        </div>

        <div className="rounded-[8px] border border-line bg-surface p-3.5 text-ink">
          <div className="eyebrow !text-[10px]">Recommended Engineering Action</div>
          <p className="mt-1 text-[12.5px] font-medium leading-relaxed">{m.action}</p>
        </div>

        {m.supporting_measurements?.length ? (
          <div className="space-y-1.5">
            <div className="eyebrow !text-[10px]">Supporting Evidence</div>
            <div className="flex flex-wrap gap-1.5">
              {m.supporting_measurements.map((s) => (
                <span key={s} className="num rounded-[4px] border border-line bg-canvas px-2 py-0.5 text-[11px] text-ink-2">
                  {s}
                </span>
              ))}
            </div>
          </div>
        ) : null}
      </div>
    </Card>
  );
}
