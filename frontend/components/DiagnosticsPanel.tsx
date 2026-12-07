"use client";

import { AlertOctagon, AlertTriangle, CheckCircle2, Info } from "lucide-react";
import { humanizeDiagnosticCode } from "@/lib/labels";
import type { PredictionResponse } from "@/lib/types";
import { anomalyTone, fmt } from "@/lib/ui";
import { Badge, Card, CardHeader } from "./primitives";

export function DiagnosticsPanel({ pred }: { pred: PredictionResponse | null }) {
  if (!pred) {
    return <div className="card h-[260px] animate-pulseDot" aria-hidden />;
  }

  const { anomaly } = pred;
  const tone = anomalyTone(anomaly.overall_category);

  return (
    <Card className="flex flex-col">
      <CardHeader
        title="Anomaly & Fault Diagnostics"
        sub="Distinguishes unusual operating patterns, sensor/data faults, and verified battery degradation risks"
        right={<Badge tone={tone}>{anomaly.overall_category}</Badge>}
      />
      <div className="flex flex-1 flex-col gap-3 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-[8px] border border-line bg-canvas/60 px-3 py-2 text-xs">
          <span className="text-ink-mute">Statistical Pattern Deviation Index</span>
          <span className="num font-semibold text-ink">
            {anomaly.statistical_anomaly_score !== null ? fmt(anomaly.statistical_anomaly_score, 4) : "—"}
            <span className="ml-1.5 font-normal text-ink-faint">(negative value indicates outlier behavior)</span>
          </span>
        </div>

        {anomaly.findings.length === 0 ? (
          <div className="flex items-start gap-2.5 rounded-[8px] border border-sage-line bg-sage-bg px-3.5 py-3 text-xs text-sage-fg">
            <CheckCircle2 size={16} className="mt-0.5 shrink-0" aria-hidden />
            <div>
              <p className="font-semibold">No active operating anomalies or fault alerts at this cycle.</p>
              <p className="mt-0.5 opacity-90">
                Voltage stability, thermal behavior, internal resistance, and capacity fade rate are all within normal limits.
              </p>
            </div>
          </div>
        ) : (
          <div className="space-y-2">
            {anomaly.findings.map((f, idx) => {
              const fTone = anomalyTone(f.category);
              const Icon = f.category === "Confirmed Engineering Fault" ? AlertOctagon : f.category === "Data Quality Error" ? Info : AlertTriangle;
              const boxCls =
                fTone === "coral"
                  ? "border-coral-line bg-coral-bg text-coral-fg"
                  : fTone === "amber"
                  ? "border-amber-line bg-amber-bg text-amber-fg"
                  : "border-line bg-canvas text-ink-2";
              return (
                <div key={`${f.code}-${idx}`} className={`rounded-[8px] border px-3 py-2.5 text-xs ${boxCls}`}>
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 font-semibold">
                      <Icon size={14} aria-hidden />
                      <span>{humanizeDiagnosticCode(f.code)}</span>
                      <span className="text-[10.5px] font-normal opacity-80">· {f.category}</span>
                    </div>
                    <span className="rounded bg-white/60 px-1.5 py-0.5 text-[10px] font-semibold uppercase">{f.severity}</span>
                  </div>
                  <p className="mt-1 leading-relaxed">{f.detail}</p>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </Card>
  );
}
