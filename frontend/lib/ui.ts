export type Tone = "sage" | "amber" | "coral" | "neutral";

export const TONE_CLASSES: Record<Tone, { bg: string; fg: string; line: string; solid: string; hex: string }> = {
  sage: { bg: "bg-sage-bg", fg: "text-sage-fg", line: "border-sage-line", solid: "bg-sage", hex: "#6B9B76" },
  amber: { bg: "bg-amber-bg", fg: "text-amber-fg", line: "border-amber-line", solid: "bg-amber", hex: "#C9962B" },
  coral: { bg: "bg-coral-bg", fg: "text-coral-fg", line: "border-coral-line", solid: "bg-coral", hex: "#D9695F" },
  neutral: { bg: "bg-canvas", fg: "text-ink-2", line: "border-line", solid: "bg-ink-mute", hex: "#787774" },
};

export const maintenanceTone = (s: string): Tone => {
  if (s === "Normal") return "sage";
  if (s === "Monitoring Required" || s === "Inspection Recommended") return "amber";
  if (s === "Engineering Review Required" || s === "Insufficient Data") return "coral";
  return "neutral";
};

export const anomalyTone = (cat: string): Tone => {
  if (cat === "Normal") return "sage";
  if (cat === "Statistical Anomaly") return "amber";
  return "coral";
};

export const readinessTone = (r: string): Tone => {
  if (r === "Ready") return "sage";
  if (r === "Review Required") return "amber";
  return "coral";
};

export const fmt = (n: number | null | undefined, d = 0) => {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return n.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
};

export const cx = (...parts: (string | false | null | undefined)[]) => parts.filter(Boolean).join(" ");

export function truncate(text: string, max: number) {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

/**
 * Fall back to rated 2.0 Ah SoH when an unconditioned low initial cycle
 * pushes initial-baseline SoH above 105% (e.g. B0033, B0038, B0052).
 */
export function resolveEffectiveSoh(
  sohInitial: number | null | undefined,
  sohNominal: number | null | undefined,
): { value: number | null; usesRatedBaseline: boolean } {
  if (
    sohInitial !== null &&
    sohInitial !== undefined &&
    sohInitial > 105 &&
    sohNominal !== null &&
    sohNominal !== undefined
  ) {
    return { value: sohNominal, usesRatedBaseline: true };
  }
  return { value: sohInitial ?? sohNominal ?? null, usesRatedBaseline: false };
}
