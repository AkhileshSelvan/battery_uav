import type { Config } from "tailwindcss";

// Warm-monochrome palette with muted sage / amber / coral status pastels.
const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}", "./lib/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#F7F6F3",
        surface: "#FFFFFF",
        line: "#EAEAEA",
        ink: { DEFAULT: "#111111", 2: "#2F3437", mute: "#787774", faint: "#A8A6A1" },
        sage: { DEFAULT: "#6B9B76", bg: "#EDF3EC", fg: "#346538", line: "#CFE0CF" },
        amber: { DEFAULT: "#C9962B", bg: "#FBF3DB", fg: "#956400", line: "#EDDDA6" },
        coral: { DEFAULT: "#D9695F", bg: "#FDEBEC", fg: "#9F2F2D", line: "#F2C4C2" },
        sky: { bg: "#E1F3FE", fg: "#1F6C9F" },
      },
      fontFamily: {
        sans: ["var(--font-geist-sans)", "SF Pro Display", "Helvetica Neue", "Segoe UI", "sans-serif"],
        mono: ["var(--font-geist-mono)", "SF Mono", "Consolas", "monospace"],
      },
      borderRadius: { card: "10px" },
      keyframes: {
        rise: { "0%": { opacity: "0", transform: "translateY(8px)" }, "100%": { opacity: "1", transform: "translateY(0)" } },
        pulseDot: { "0%,100%": { opacity: "1" }, "50%": { opacity: "0.35" } },
      },
      animation: {
        rise: "rise 600ms cubic-bezier(0.16, 1, 0.3, 1) both",
        pulseDot: "pulseDot 2s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};

export default config;
