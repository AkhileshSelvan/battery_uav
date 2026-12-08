import type { Metadata } from "next";
import { GeistSans } from "geist/font/sans";
import { GeistMono } from "geist/font/mono";
import "./globals.css";

export const metadata: Metadata = {
  title: "NASA Battery Intelligence",
  description:
    "NASA PCoE Li-ion Battery Predictive Intelligence: direct measurements, calculated KPIs, conformal ML forecasts, SHAP explainability, and validated NLP briefs.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${GeistSans.variable} ${GeistMono.variable}`}>
      <body suppressHydrationWarning className="min-h-screen bg-canvas text-ink-2 antialiased">{children}</body>
    </html>
  );
}
