"use client";

import { Pause, Play, Printer, RotateCcw } from "lucide-react";
import type { BatteryListItem } from "@/lib/types";
import { fmt } from "@/lib/ui";

const HORIZONS = [5, 10, 20, 30];

export function ControlBar({
  batteries,
  selectedId,
  onSelectId,
  cycleIdx,
  maxCycle,
  onCycleIdx,
  playing,
  onTogglePlay,
  playStep,
  onPlayStep,
  horizonCycles,
  onHorizonCycles,
  onExport,
}: {
  batteries: BatteryListItem[];
  selectedId: string;
  onSelectId: (id: string) => void;
  cycleIdx: number | null;
  maxCycle: number;
  onCycleIdx: (c: number | undefined) => void;
  playing: boolean;
  onTogglePlay: () => void;
  playStep: number;
  onPlayStep: (s: number) => void;
  horizonCycles: number;
  onHorizonCycles: (h: number) => void;
  onExport: () => void;
}) {
  const currentCycle = cycleIdx ?? maxCycle;
  return (
    <div className="card flex flex-wrap items-center gap-x-5 gap-y-3 px-4 py-3">
      <div className="flex flex-col gap-1">
        <label htmlFor="nasa-battery-select" className="eyebrow">
          Battery Cell ({batteries.length} Monitored)
        </label>
        <select
          id="nasa-battery-select"
          value={selectedId}
          onChange={(e) => {
            onSelectId(e.target.value);
            onCycleIdx(undefined);
          }}
          className="h-9 rounded-[6px] border border-line bg-surface px-3 font-mono text-[13px] font-medium text-ink"
        >
          {batteries.map((b) => (
            <option key={b.battery_id} value={b.battery_id}>
              {b.battery_id} · {b.ambient_temperature}°C · Health {fmt(b.latest_soh_initial_pct, 1)}% ({b.valid_cycles} cycles)
              {b.is_crashed_cohort ? " · Crash Cohort" : ""}
            </option>
          ))}
        </select>
      </div>

      <div className="flex min-w-[300px] flex-1 basis-[320px] items-center gap-2.5">
        <button
          type="button"
          onClick={onTogglePlay}
          disabled={maxCycle <= 1}
          aria-label={playing ? "Pause cycle replay" : "Play cycle replay"}
          className="flex h-9 shrink-0 items-center gap-1.5 rounded-[6px] border border-line bg-ink px-3 text-xs font-medium text-white transition hover:opacity-90 disabled:opacity-40"
        >
          {playing ? <Pause size={13} aria-hidden /> : <Play size={13} aria-hidden />}
          {playing ? "Pause" : "Play"}
        </button>

        <button
          type="button"
          onClick={() => onCycleIdx(1)}
          disabled={maxCycle <= 1}
          title="Jump to Cycle 1"
          aria-label="Reset to Cycle 1"
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-[6px] border border-line bg-surface text-ink-2 transition hover:bg-canvas disabled:opacity-40"
        >
          <RotateCcw size={14} aria-hidden />
        </button>

        <div className="flex shrink-0 rounded-[6px] border border-line bg-canvas p-0.5 text-[11px]">
          {[1, 5].map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => onPlayStep(s)}
              className={`rounded-[4px] px-1.5 py-1 font-medium ${
                playStep === s ? "bg-surface text-ink shadow-sm" : "text-ink-mute hover:text-ink"
              }`}
              title={`Advance ${s} cycle${s > 1 ? "s" : ""} per frame`}
            >
              {s}×
            </button>
          ))}
        </div>

        <div className="flex-1">
          <div className="flex items-baseline justify-between">
            <label htmlFor="cycle-scrubber" className="eyebrow">
              Aging Cycle {playing ? "· Replaying" : ""}
            </label>
            <span className="num text-[13px] font-medium text-ink">
              Cycle {currentCycle} <span className="text-ink-faint">/ {maxCycle}</span>
            </span>
          </div>
          <input
            id="cycle-scrubber"
            type="range"
            min={1}
            max={Math.max(1, maxCycle)}
            step={1}
            value={currentCycle}
            onChange={(e) => onCycleIdx(Number(e.target.value))}
            className="scrubber"
            style={{ ["--fill" as string]: `${maxCycle > 1 ? ((currentCycle - 1) / (maxCycle - 1)) * 100 : 100}%` }}
          />
        </div>
      </div>

      <div className="flex flex-col gap-1">
        <span className="eyebrow">Forecast Horizon</span>
        <div role="group" aria-label="Forecast horizon cycles" className="flex gap-1">
          {HORIZONS.map((h) => (
            <button
              key={h}
              type="button"
              onClick={() => onHorizonCycles(h)}
              aria-pressed={horizonCycles === h}
              className={`rounded-[6px] border px-2.5 py-1.5 text-xs font-medium ${
                horizonCycles === h ? "border-ink bg-ink text-white" : "border-line bg-surface text-ink-2 hover:bg-canvas"
              }`}
            >
              +{h} cyc
            </button>
          ))}
        </div>
      </div>

      <button
        type="button"
        onClick={onExport}
        className="flex h-9 items-center gap-2 rounded-[6px] border border-line bg-surface px-3.5 text-[13px] font-medium text-ink transition hover:bg-canvas"
      >
        <Printer size={15} aria-hidden />
        Print Report
      </button>
    </div>
  );
}
