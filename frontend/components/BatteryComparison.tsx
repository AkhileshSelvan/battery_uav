"use client";

import { useMemo, useState } from "react";
import { ArrowUpDown, BatteryCharging, Flame, ShieldAlert, TrendingDown } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import type { BatteryListItem } from "@/lib/types";
import { TONE_CLASSES, fmt, resolveEffectiveSoh } from "@/lib/ui";
import { classifyCellHealth } from "./CellHealthGrid";
import { Badge, Card, CardHeader, Dot, Meter } from "./primitives";

type SortKey = "battery_id" | "ambient_temperature" | "valid_cycles" | "initial_cap_Ah" | "latest_cap_Ah" | "latest_soh_initial_pct";
type FilterTier = "all" | "Safe" | "Medium" | "Unsafe" | "cold" | "room" | "hot";

export function BatteryComparison({
  batteries,
  selectedId,
  onInspectBattery,
}: {
  batteries: BatteryListItem[];
  selectedId: string;
  onInspectBattery: (id: string) => void;
}) {
  const [sortKey, setSortKey] = useState<SortKey>("battery_id");
  const [asc, setAsc] = useState(true);
  const [filterTier, setFilterTier] = useState<FilterTier>("all");

  const stats = useMemo(() => {
    let safe = 0;
    let medium = 0;
    let unsafe = 0;
    let eolReached = 0;
    let sohSum = 0;
    let sohCount = 0;
    let capSum = 0;
    let capCount = 0;

    const thermalBuckets: Record<string, { label: string; count: number; initSum: number; latestSum: number; sohSum: number }> = {
      cold: { label: "Cold (4 °C)", count: 0, initSum: 0, latestSum: 0, sohSum: 0 },
      room: { label: "Room (22–24 °C)", count: 0, initSum: 0, latestSum: 0, sohSum: 0 },
      hot: { label: "High Temp (43–44 °C)", count: 0, initSum: 0, latestSum: 0, sohSum: 0 },
    };

    for (const b of batteries) {
      const { label } = classifyCellHealth(b);
      if (label === "Safe") safe += 1;
      else if (label === "Medium") medium += 1;
      else unsafe += 1;

      if (!b.is_censored) eolReached += 1;
      const { value: effSoh } = resolveEffectiveSoh(b.latest_soh_initial_pct, b.latest_soh_nominal_pct);
      if (effSoh !== null) {
        sohSum += effSoh;
        sohCount += 1;
      }
      if (b.latest_cap_Ah !== null) {
        capSum += b.latest_cap_Ah;
        capCount += 1;
      }

      const bucketKey = b.ambient_temperature <= 10 ? "cold" : b.ambient_temperature >= 35 ? "hot" : "room";
      const bk = thermalBuckets[bucketKey];
      if (b.initial_cap_Ah !== null && b.latest_cap_Ah !== null && effSoh !== null) {
        bk.count += 1;
        bk.initSum += b.initial_cap_Ah;
        bk.latestSum += b.latest_cap_Ah;
        bk.sohSum += effSoh;
      }
    }

    const thermalData = Object.values(thermalBuckets).map((bk) => ({
      regime: bk.label,
      cells: bk.count,
      avgInitialCap: bk.count ? Number((bk.initSum / bk.count).toFixed(3)) : 0,
      avgLatestCap: bk.count ? Number((bk.latestSum / bk.count).toFixed(3)) : 0,
      avgHealthPct: bk.count ? Number((bk.sohSum / bk.count).toFixed(1)) : 0,
    }));

    return {
      total: batteries.length,
      safe,
      medium,
      unsafe,
      eolReached,
      ongoing: batteries.length - eolReached,
      avgSoh: sohCount ? sohSum / sohCount : null,
      avgCap: capCount ? capSum / capCount : null,
      thermalData,
    };
  }, [batteries]);

  const scatterData = useMemo(() => {
    return batteries
      .filter((b) => {
        const { value } = resolveEffectiveSoh(b.latest_soh_initial_pct, b.latest_soh_nominal_pct);
        return b.latest_re_mOhm !== null && value !== null;
      })
      .map((b) => {
        const { tone, label } = classifyCellHealth(b);
        const { value: effSoh, usesRatedBaseline } = resolveEffectiveSoh(
          b.latest_soh_initial_pct,
          b.latest_soh_nominal_pct,
        );
        return {
          battery_id: b.battery_id,
          re_mOhm: Number(b.latest_re_mOhm!.toFixed(2)),
          soh_pct: Number(effSoh!.toFixed(1)),
          usesRatedBaseline,
          cap_Ah: Number((b.latest_cap_Ah ?? 0).toFixed(3)),
          temp_c: b.ambient_temperature,
          tier: label,
          color: TONE_CLASSES[tone].hex,
        };
      });
  }, [batteries]);

  const filtered = useMemo(() => {
    const base = batteries.filter((b) => {
      if (filterTier === "all") return true;
      if (filterTier === "Safe" || filterTier === "Medium" || filterTier === "Unsafe") {
        return classifyCellHealth(b).label === filterTier;
      }
      if (filterTier === "cold") return b.ambient_temperature <= 10;
      if (filterTier === "hot") return b.ambient_temperature >= 35;
      return b.ambient_temperature > 10 && b.ambient_temperature < 35;
    });
    return [...base].sort((a, b) => {
      const va =
        sortKey === "latest_soh_initial_pct"
          ? resolveEffectiveSoh(a.latest_soh_initial_pct, a.latest_soh_nominal_pct).value
          : a[sortKey];
      const vb =
        sortKey === "latest_soh_initial_pct"
          ? resolveEffectiveSoh(b.latest_soh_initial_pct, b.latest_soh_nominal_pct).value
          : b[sortKey];
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      if (typeof va === "string" && typeof vb === "string") {
        return asc ? va.localeCompare(vb) : vb.localeCompare(va);
      }
      return asc ? Number(va) - Number(vb) : Number(vb) - Number(va);
    });
  }, [batteries, filterTier, sortKey, asc]);

  const toggleSort = (k: SortKey) => {
    if (sortKey === k) setAsc(!asc);
    else {
      setSortKey(k);
      setAsc(k === "battery_id");
    }
  };

  return (
    <div className="flex flex-col gap-3">
      {/* Executive Fleet Summary KPI Strip */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Card className="p-4">
          <div className="flex items-center justify-between">
            <span className="eyebrow">Monitored Battery Fleet</span>
            <BatteryCharging size={15} className="text-ink-mute" aria-hidden />
          </div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="num text-[28px] font-semibold leading-none text-ink">{stats.total}</span>
            <span className="text-xs text-ink-mute">Li-Ion Cells (18650 · 2.0 Ah Rated)</span>
          </div>
          <p className="mt-2 text-xs text-ink-mute">Tested across 4 °C, 22–24 °C, and 43–44 °C chambers</p>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between">
            <span className="eyebrow">Fleet Health Mix</span>
            <ShieldAlert size={15} className="text-ink-mute" aria-hidden />
          </div>
          <div className="mt-2 flex items-center gap-3 text-xs font-semibold">
            <span className="inline-flex items-center gap-1 text-sage-fg">
              <Dot tone="sage" /> {stats.safe} Safe
            </span>
            <span className="inline-flex items-center gap-1 text-amber-fg">
              <Dot tone="amber" /> {stats.medium} Medium
            </span>
            <span className="inline-flex items-center gap-1 text-coral-fg">
              <Dot tone="coral" /> {stats.unsafe} Unsafe
            </span>
          </div>
          <div className="mt-2.5 flex h-2.5 w-full overflow-hidden rounded-full bg-canvas">
            <div className="bg-sage" style={{ width: `${stats.total ? (stats.safe / stats.total) * 100 : 0}%` }} />
            <div className="bg-amber" style={{ width: `${stats.total ? (stats.medium / stats.total) * 100 : 0}%` }} />
            <div className="bg-coral" style={{ width: `${stats.total ? (stats.unsafe / stats.total) * 100 : 0}%` }} />
          </div>
          <p className="mt-1.5 text-[11px] text-ink-mute">Safe ≥ 85% · Medium 75–85% · Unsafe &lt; 75% or crashed</p>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between">
            <span className="eyebrow">Fleet Average Retention</span>
            <TrendingDown size={15} className="text-ink-mute" aria-hidden />
          </div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="num text-[28px] font-semibold leading-none text-ink">{fmt(stats.avgSoh, 1)}%</span>
            <span className="num text-xs text-ink-mute">Avg Health ({fmt(stats.avgCap, 2)} Ah)</span>
          </div>
          <p className="mt-2 text-xs text-ink-mute">Measured relative to each cell&apos;s verified initial capacity</p>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between">
            <span className="eyebrow">Lifecycle Status</span>
            <Flame size={15} className="text-ink-mute" aria-hidden />
          </div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="num text-[28px] font-semibold leading-none text-ink">{stats.eolReached}</span>
            <span className="text-xs text-ink-mute">Reached 80% End-of-Life</span>
          </div>
          <p className="mt-2 text-xs text-ink-mute">{stats.ongoing} cells still above end-of-life threshold</p>
        </Card>
      </div>

      {/* Inspiring Visual Analytics Grid */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <Card>
          <CardHeader
            title="Operating Temperature Impact on Usable Capacity"
            sub="Compares average initial vs. current usable capacity (Ah) across chamber thermal regimes"
          />
          <div className="h-[275px] p-3">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={stats.thermalData} margin={{ top: 10, right: 16, bottom: 4, left: 0 }}>
                <CartesianGrid stroke="#EAEAEA" vertical={false} />
                <XAxis dataKey="regime" tick={{ fontSize: 11, fill: "#37352F" }} />
                <YAxis domain={[0, 2.2]} tick={{ fontSize: 11, fill: "#787774" }} width={40} tickFormatter={(v) => `${v} Ah`} />
                <Tooltip
                  contentStyle={{ border: "1px solid #EAEAEA", borderRadius: 8, fontSize: 12 }}
                  formatter={(v, name) => [`${fmt(Number(v), 3)} Ah`, String(name)]}
                />
                <Legend verticalAlign="top" height={28} wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="avgInitialCap" name="Initial Capacity (Ah)" fill="#1F6C9F" radius={[4, 4, 0, 0]} />
                <Bar dataKey="avgLatestCap" name="Latest Capacity (Ah)" fill="#111111" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <CardHeader
            title="Health vs. Internal Resistance Correlation"
            sub="Valid electrolyte resistance (Re mΩ) vs. remaining health (%) — colored by safety tier"
          />
          <div className="h-[275px] p-3">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 18, bottom: 8, left: 4 }}>
                <CartesianGrid stroke="#EAEAEA" />
                <XAxis
                  type="number"
                  dataKey="re_mOhm"
                  name="Electrolyte Resistance"
                  unit=" mΩ"
                  tick={{ fontSize: 11, fill: "#787774" }}
                />
                <YAxis
                  type="number"
                  dataKey="soh_pct"
                  name="Battery Health"
                  unit="%"
                  domain={[0, 105]}
                  tick={{ fontSize: 11, fill: "#787774" }}
                  width={40}
                />
                <ZAxis type="number" dataKey="cap_Ah" range={[60, 220]} />
                <Tooltip
                  cursor={{ strokeDasharray: "3 3" }}
                  contentStyle={{ border: "1px solid #EAEAEA", borderRadius: 8, fontSize: 12 }}
                  formatter={(val, name, item) => {
                    if (name === "Battery Health") {
                      const rated = item?.payload?.usesRatedBaseline ? " (rated)" : "";
                      return [`${val}%${rated}`, String(name)];
                    }
                    return [`${val} mΩ`, String(name)];
                  }}
                  labelFormatter={(_, payload) => {
                    const pt = payload?.[0]?.payload;
                    return pt ? `${pt.battery_id} · ${pt.tier} (${pt.temp_c}°C)` : "";
                  }}
                />
                <Scatter name="Batteries" data={scatterData}>
                  {scatterData.map((entry) => (
                    <Cell key={entry.battery_id} fill={entry.color} />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Full Fleet Table */}
      <Card>
        <CardHeader
          title="Complete 34-Cell Fleet Health Directory"
          sub="Click any row to open full live telemetry, cycle replay, and forecast drivers"
          right={
            <div className="flex flex-wrap gap-1">
              {(
                [
                  ["all", `All (${batteries.length})`],
                  ["Safe", "Safe"],
                  ["Medium", "Medium"],
                  ["Unsafe", "Unsafe"],
                  ["cold", "Cold 4°C"],
                  ["room", "Room 22–24°C"],
                  ["hot", "Hot 43–44°C"],
                ] as [FilterTier, string][]
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setFilterTier(key)}
                  className={`rounded-[6px] border px-2.5 py-1 text-xs font-medium ${
                    filterTier === key ? "border-ink bg-ink text-white" : "border-line bg-surface text-ink-2 hover:bg-canvas"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          }
        />
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-line bg-canvas/60 text-[10.5px] font-semibold uppercase tracking-[0.04em] text-ink-mute">
                {[
                  ["battery_id", "Cell ID"],
                  [null, "Status Tier"],
                  ["ambient_temperature", "Test Temp"],
                  ["valid_cycles", "Cycles"],
                  ["initial_cap_Ah", "Initial Cap"],
                  ["latest_cap_Ah", "Current Cap"],
                  ["latest_soh_initial_pct", "Health Indicator"],
                  [null, "Resistance (Re / Rct)"],
                  [null, "Charge / Energy Eff."],
                  [null, "Lifecycle & Quality"],
                ].map(([k, label], idx) => (
                  <th key={idx} className="whitespace-nowrap px-3 py-2.5">
                    {k ? (
                      <button type="button" onClick={() => toggleSort(k as SortKey)} className="inline-flex items-center gap-1 hover:text-ink">
                        {label}
                        <ArrowUpDown size={11} aria-hidden />
                      </button>
                    ) : (
                      label
                    )}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {filtered.map((b) => {
                const { tone, label } = classifyCellHealth(b);
                const { value: effSoh, usesRatedBaseline } = resolveEffectiveSoh(
                  b.latest_soh_initial_pct,
                  b.latest_soh_nominal_pct,
                );
                return (
                  <tr
                    key={b.battery_id}
                    onClick={() => onInspectBattery(b.battery_id)}
                    className={`cursor-pointer transition-colors hover:bg-canvas/70 ${b.battery_id === selectedId ? "bg-sky-bg/40" : ""}`}
                  >
                    <td className="num px-3 py-2 font-semibold text-ink">{b.battery_id}</td>
                    <td className="px-3 py-2">
                      <Badge tone={tone}>{b.is_crashed_cohort ? "Unsafe · Crash" : label}</Badge>
                    </td>
                    <td className="num px-3 py-2 text-ink-2">{b.ambient_temperature} °C</td>
                    <td className="num px-3 py-2 text-ink-2">{b.valid_cycles}</td>
                    <td className="num px-3 py-2 text-ink-2">{fmt(b.initial_cap_Ah, 3)} Ah</td>
                    <td className="num px-3 py-2 font-medium text-ink">{fmt(b.latest_cap_Ah, 3)} Ah</td>
                    <td className="px-3 py-2">
                      <div
                        className="flex w-36 items-center gap-2"
                        title={
                          usesRatedBaseline
                            ? `Rated 2.0 Ah SoH (unconditioned initial cycle ${fmt(b.latest_soh_initial_pct, 1)}%)`
                            : undefined
                        }
                      >
                        <div className="flex-1">
                          <Meter value={effSoh ?? 0} tone={tone} tick={80} label={`${b.battery_id} health`} />
                        </div>
                        <span className="num w-14 text-right font-semibold text-ink">
                          {fmt(effSoh, 1)}%
                          {usesRatedBaseline ? <span className="ml-0.5 text-[9px] font-normal text-ink-mute">R</span> : null}
                        </span>
                      </div>
                    </td>
                    <td className="num px-3 py-2 text-ink-2">
                      {b.latest_re_mOhm !== null || b.latest_rct_mOhm !== null
                        ? `${fmt(b.latest_re_mOhm, 1)} / ${fmt(b.latest_rct_mOhm, 1)} mΩ`
                        : "—"}
                    </td>
                    <td className="num px-3 py-2 text-ink-2">
                      {b.latest_ce_pct !== null ? `${fmt(b.latest_ce_pct, 1)}% / ${fmt(b.latest_ee_pct, 1)}%` : "—"}
                    </td>
                    <td className="px-3 py-2">
                      <div className="flex flex-wrap gap-1">
                        <Badge tone={b.is_censored ? "neutral" : "sage"}>
                          {b.is_censored ? "Ongoing" : `EoL @ Cyc ${b.eol_cycle_idx}`}
                        </Badge>
                        {(b.early_voltage_cutoffs ?? 0) > 0 ? <Badge tone="amber">{b.early_voltage_cutoffs} Voltage Cutoff</Badge> : null}
                        {(b.partial_test_stops ?? 0) > 0 ? <Badge tone="neutral">{b.partial_test_stops} Partial Stop</Badge> : null}
                        {b.invalid_eis_fits > 0 ? <Badge tone="coral">{b.invalid_eis_fits} Bad Resistance</Badge> : null}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
