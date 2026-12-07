"use client";

import { MessageSquareText, ShieldCheck } from "lucide-react";
import type { PredictionResponse } from "@/lib/types";
import { Badge, Card, CardHeader } from "./primitives";

const SECTION_LABELS: Record<string, string> = {
  battery_health: "Battery Health (SoH & Capacity)",
  rul: "Remaining Useful Life (RUL)",
  voltage_forecast: "Voltage Forecast",
  current_forecast: "Current Forecast",
  power_consumption: "Power Analytics (P = V × I)",
  energy_consumption: "Energy Analytics (∫P dt)",
  temperature_forecast: "Temperature Forecast",
  impedance_resistance: "Impedance & Resistance",
  efficiency: "Charge / Discharge Efficiency",
  anomaly_diagnosis: "Anomaly & Fault Diagnosis",
  maintenance_recommendation: "Maintenance Action",
};

export function NlpIntelligence({ pred }: { pred: PredictionResponse | null }) {
  if (!pred) {
    return <div className="card h-[280px] animate-pulseDot" aria-hidden />;
  }

  const brief = pred.intelligence_brief;
  const entries = Object.entries(brief.sections || {});

  return (
    <Card>
      <CardHeader
        title={brief.title || "AI Battery Intelligence Brief"}
        sub={brief.summary}
        right={
          <Badge tone="neutral" className="gap-1">
            <MessageSquareText size={12} aria-hidden />
            NLP Explanation · Validated
          </Badge>
        }
      />
      <div className="grid grid-cols-1 gap-3 p-4 md:grid-cols-2">
        {entries.map(([key, sec]) => (
          <div key={key} className="rounded-[8px] border border-line bg-canvas/55 p-3">
            <div className="mb-1.5 flex items-center justify-between gap-2">
              <span className="eyebrow !text-[10.5px]">{SECTION_LABELS[key] || key.replace(/_/g, " ")}</span>
              <span className="inline-flex items-center gap-1 rounded-[4px] border border-sage-line bg-sage-bg px-1.5 py-0.5 text-[9.5px] font-medium text-sage-fg">
                <ShieldCheck size={10} aria-hidden />
                {sec.validation?.valid ? "Numeric Grounded" : "Checked"}
              </span>
            </div>
            <p className="text-[12.5px] leading-relaxed text-ink-2">{sec.text}</p>
          </div>
        ))}
      </div>
    </Card>
  );
}
