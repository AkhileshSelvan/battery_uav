export function Footer() {
  return (
    <footer className="mt-1 flex flex-wrap items-center justify-center gap-x-3 gap-y-1 pb-2 text-xs text-ink-mute print:hidden">
      <span>NASA Ames Li-Ion Battery Aging Dataset (34 Cells)</span>
      <span aria-hidden>·</span>
      <span>Calibrated 90% Forecast Uncertainty Ranges</span>
      <span aria-hidden>·</span>
      <span>Explainable Feature Drivers + Verified Engineering Briefs</span>
    </footer>
  );
}
