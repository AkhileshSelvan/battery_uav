"use client";

import { ClipboardCheck, ShieldAlert, Wrench } from "lucide-react";
import type { PredictionResponse } from "@/lib/types";
import { maintenanceTone, readinessTone } from "@/lib/ui";
import { Badge, Card, CardHeader } from "./primitives";

export function MaintenancePanel({ pred }: { pred: PredictionResponse | null }) {
  if (!pred) {
    return <div className="card h-[260px] animate-pulseDot" aria-hidden />;
  }

  const { maintenance: m, readiness: r } = pred;
  const mTone = maintenanceTone(m.status);
  const rTone = readinessTone(r.readiness_status);

  return (
    <Card className="flex flex-col">
      <CardHeader
        title="Engineering Maintenance & Readiness"
        sub="Rule-backed recommendations grounded in NASA EoL, capacity fade rate, thermal, and EIS thresholds"
        right={<Badge tone={mTone}>{m.status}</Badge>}
      />
      <div className="flex flex-1 flex-col gap-3 p-4 text-xs">
        <div className="rounded-[8px] border border-line bg-canvas/55 p-3">
          <div className="flex items-center justify-between gap-2">
            <span className="eyebrow !text-[10px] flex items-center gap-1">
              <Wrench size={11} aria-hidden /> Detected Issue
            </span>
            {m.inspection_required ? <Badge tone="amber">Inspection Required</Badge> : <Badge tone="sage">Routine Monitoring</Badge>}
          </div>
          <p className="mt-1 text-[13px] font-semibold text-ink">{m.detected_issue}</p>
          <p className="mt-1 leading-relaxed text-ink-2">{m.why_it_matters}</p>
          <div className="mt-2 rounded-[6px] border border-line bg-surface px-2.5 py-2 text-ink">
            <span className="font-semibold">Recommended Action: </span>
            {m.action}
          </div>
          {m.supporting_measurements?.length ? (
            <div className="mt-2 flex flex-wrap gap-1.5">
              {m.supporting_measurements.map((s) => (
                <span key={s} className="num rounded-[4px] border border-line bg-surface px-2 py-0.5 text-[11px] text-ink-mute">
                  {s}
                </span>
              ))}
            </div>
          ) : null}
        </div>

        <div className="rounded-[8px] border border-line bg-surface p-3">
          <div className="flex items-center justify-between gap-2">
            <span className="eyebrow !text-[10px] flex items-center gap-1">
              {rTone === "coral" ? <ShieldAlert size={11} aria-hidden /> : <ClipboardCheck size={11} aria-hidden />}
              Operational Test Readiness
            </span>
            <Badge tone={rTone}>{r.readiness_status}</Badge>
          </div>
          <p className="mt-1 leading-relaxed text-ink-2">{r.summary}</p>
          {r.conditions_requiring_attention?.length ? (
            <ul className="mt-1.5 list-disc space-y-0.5 pl-4 text-ink-mute">
              {r.conditions_requiring_attention.map((c) => (
                <li key={c}>{c}</li>
              ))}
            </ul>
          ) : null}
        </div>
      </div>
    </Card>
  );
}
