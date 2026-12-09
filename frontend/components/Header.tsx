"use client";

import { Activity } from "lucide-react";
import { cx, maintenanceTone } from "@/lib/ui";
import { Badge, Dot } from "./primitives";

export type View = "live" | "pack" | "compare" | "models";

const TABS: { id: View; label: string }[] = [
  { id: "live", label: "Live Analytics & Forecast" },
  { id: "pack", label: "Pack Matrix & Thermal" },
  { id: "compare", label: "Fleet Comparison" },
  { id: "models", label: "Accuracy & Key Drivers" },
];

export function Header({
  view,
  onView,
  maintStatus,
  online,
}: {
  view: View;
  onView: (v: View) => void;
  maintStatus: string | null;
  online: boolean;
}) {
  const tone = maintStatus ? maintenanceTone(maintStatus) : "neutral";
  return (
    <header className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
      <div className="flex items-center gap-3">
        <div className="flex h-9 w-9 items-center justify-center rounded-[8px] bg-ink text-white">
          <Activity size={18} strokeWidth={2.25} aria-hidden />
        </div>
        <div>
          <h1 className="text-[17px] font-semibold leading-5 tracking-[0.04em] text-ink">
            BATTERY INTELLIGENCE PLATFORM
          </h1>
          <p className="text-xs text-ink-mute">
            NASA Li-Ion Cell Prognostics · Calibrated 90% Uncertainty Bounds · Plain-English Diagnostics
          </p>
        </div>
      </div>

      <nav aria-label="View" className="flex flex-wrap rounded-[8px] border border-line bg-surface p-0.5">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => onView(t.id)}
            aria-pressed={view === t.id}
            className={cx(
              "rounded-[6px] px-3.5 py-1.5 text-[13px] font-medium transition-colors",
              view === t.id ? "bg-ink text-white" : "text-ink-mute hover:bg-canvas hover:text-ink",
            )}
          >
            {t.label}
          </button>
        ))}
      </nav>

      {online ? (
        <Badge tone={tone} className="px-3 py-1.5 text-xs">
          <Dot tone={tone} pulse />
          SYSTEM ONLINE {maintStatus ? `· ${maintStatus.toUpperCase()}` : ""}
        </Badge>
      ) : (
        <Badge tone="coral" className="px-3 py-1.5 text-xs">
          <Dot tone="coral" />
          SYSTEM OFFLINE
        </Badge>
      )}
    </header>
  );
}
