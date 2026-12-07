import type { ReactNode } from "react";
import { TONE_CLASSES, cx, type Tone } from "@/lib/ui";

export function Badge({ tone, children, className }: { tone: Tone; children: ReactNode; className?: string }) {
  const t = TONE_CLASSES[tone];
  return (
    <span
      className={cx(
        "inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-[3px] text-[11px] font-semibold uppercase leading-4 tracking-[0.06em]",
        t.bg,
        t.fg,
        t.line,
        className,
      )}
    >
      {children}
    </span>
  );
}

export function Dot({ tone, pulse = false }: { tone: Tone; pulse?: boolean }) {
  return (
    <span
      aria-hidden
      className={cx("inline-block h-2 w-2 rounded-full", TONE_CLASSES[tone].solid, pulse && "animate-pulseDot")}
    />
  );
}

export function Card({ className, children }: { className?: string; children: ReactNode }) {
  return <section className={cx("card", className)}>{children}</section>;
}

export function CardHeader({ title, right, sub }: { title: string; right?: ReactNode; sub?: string }) {
  return (
    <header className="flex items-start justify-between gap-3 border-b border-line px-4 py-3">
      <div>
        <h2 className="eyebrow">{title}</h2>
        {sub ? <p className="mt-0.5 text-xs text-ink-mute">{sub}</p> : null}
      </div>
      {right}
    </header>
  );
}

/** Horizontal meter with an optional threshold tick (value and tick are 0..100). */
export function Meter({
  value,
  tone,
  tick,
  label,
}: {
  value: number;
  tone: Tone;
  tick?: number;
  label?: string;
}) {
  const v = Math.max(0, Math.min(100, value));
  return (
    <div className="relative h-1.5 w-full rounded-full bg-line" role="img" aria-label={label}>
      <div className={cx("h-full rounded-full transition-[width] duration-500", TONE_CLASSES[tone].solid)} style={{ width: `${v}%` }} />
      {tick !== undefined ? (
        <span className="absolute top-[-3px] h-3 w-px bg-ink" style={{ left: `${Math.max(0, Math.min(100, tick))}%` }} aria-hidden />
      ) : null}
    </div>
  );
}
