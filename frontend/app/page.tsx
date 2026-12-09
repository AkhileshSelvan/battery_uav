"use client";

import { useCallback, useEffect, useState } from "react";
import { RefreshCw, WifiOff } from "lucide-react";
import {
  API_BASE,
  getBatteries,
  getBatteryHistory,
  getBatteryOverview,
  getBatteryPhysics,
  getHealth,
  getModelPerformance,
  predictBattery,
} from "@/lib/api";
import type {
  BatteryHistoryResponse,
  BatteryListItem,
  BatteryOverviewResponse,
  BatteryPhysicsResponse,
  ModelPerformanceResponse,
  PredictionResponse,
} from "@/lib/types";
import { AutoencoderXaiAndPackPanel } from "@/components/AutoencoderXaiAndPackPanel";
import { BatteryComparison } from "@/components/BatteryComparison";
import { BatteryOverview } from "@/components/BatteryOverview";
import { CellHealthGrid } from "@/components/CellHealthGrid";
import { ControlBar } from "@/components/ControlBar";
import { DegradationCharts } from "@/components/DegradationCharts";
import { DiagnosticsPanel } from "@/components/DiagnosticsPanel";
import { Footer } from "@/components/Footer";
import { Header, type View } from "@/components/Header";
import { HealthForecastGrid } from "@/components/HealthForecastGrid";
import { InspectionReport } from "@/components/InspectionReport";
import { MaintenancePanel } from "@/components/MaintenancePanel";
import { MissionReadiness } from "@/components/MissionReadiness";
import { ModelPerformance } from "@/components/ModelPerformance";
import { NlpIntelligence } from "@/components/NlpIntelligence";
import { OperationalForecasts } from "@/components/OperationalForecasts";
import { PackMatrixView } from "@/components/PackMatrixView";
import { PhysicsAndPrognosticsPanel } from "@/components/PhysicsAndPrognosticsPanel";

const RETRY_MS = 3000;

export default function Page() {
  const [view, setView] = useState<View>("live");
  const [batteries, setBatteries] = useState<BatteryListItem[]>([]);
  const [selectedId, setSelectedId] = useState("B0007");
  const [cycleIdx, setCycleIdx] = useState<number | undefined>(undefined);
  const [playing, setPlaying] = useState(false);
  const [playStep, setPlayStep] = useState(1);
  const [cycleLoading, setCycleLoading] = useState(false);
  const [horizonCycles, setHorizonCycles] = useState(10);

  const [overview, setOverview] = useState<BatteryOverviewResponse | null>(null);
  const [history, setHistory] = useState<BatteryHistoryResponse | null>(null);
  const [pred, setPred] = useState<PredictionResponse | null>(null);
  const [physics, setPhysics] = useState<BatteryPhysicsResponse | null>(null);
  const [perf, setPerf] = useState<ModelPerformanceResponse | null>(null);

  const [error, setError] = useState<string | null>(null);
  const [perfError, setPerfError] = useState<string | null>(null);
  const [retryTick, setRetryTick] = useState(0);
  const [perfTick, setPerfTick] = useState(0);
  const [online, setOnline] = useState(true);
  const [reportTime, setReportTime] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    Promise.all([getHealth(ctrl.signal), getBatteries(ctrl.signal)])
      .then(([, list]) => {
        setBatteries(list);
        setOnline(true);
        setError(null);
        if (list.length > 0 && !list.some((b) => b.battery_id === selectedId)) {
          setSelectedId(list[0].battery_id);
        }
      })
      .catch((e: unknown) => {
        if (ctrl.signal.aborted) return;
        setOnline(false);
        setError(e instanceof Error ? e.message : String(e));
      });
    return () => ctrl.abort();
  }, [retryTick]);

  useEffect(() => {
    if (!selectedId) return;
    const ctrl = new AbortController();
    setCycleLoading(true);
    Promise.all([
      getBatteryOverview(selectedId, cycleIdx, ctrl.signal),
      getBatteryHistory(selectedId, cycleIdx, ctrl.signal),
      predictBattery({ battery_id: selectedId, horizon_cycles: horizonCycles, cycle_idx: cycleIdx }, ctrl.signal),
      getBatteryPhysics(selectedId, cycleIdx, ctrl.signal).catch(() => null),
    ])
      .then(([ov, hi, pr, ph]) => {
        setOverview(ov);
        setHistory(hi);
        setPred(pr);
        setPhysics(ph);
        setOnline(true);
        setError(null);
      })
      .catch((e: unknown) => {
        if (ctrl.signal.aborted) return;
        setError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (!ctrl.signal.aborted) {
          setCycleLoading(false);
        }
      });
    return () => ctrl.abort();
  }, [selectedId, cycleIdx, horizonCycles, retryTick]);

  useEffect(() => {
    if (!error) return;
    const t = setTimeout(() => setRetryTick((n) => n + 1), RETRY_MS);
    return () => clearTimeout(t);
  }, [error, retryTick]);

  useEffect(() => {
    if (view !== "models") return;
    const ctrl = new AbortController();
    getModelPerformance(ctrl.signal)
      .then((p) => {
        setPerf(p);
        setPerfError(null);
      })
      .catch((e: unknown) => {
        if (!ctrl.signal.aborted) setPerfError(e instanceof Error ? e.message : String(e));
      });
    return () => ctrl.abort();
  }, [view, perfTick]);

  const exportReport = useCallback(() => {
    setReportTime(new Date().toLocaleString());
    setTimeout(() => window.print(), 80);
  }, []);

  const currentBatteryMeta = batteries.find((b) => b.battery_id === selectedId);
  const maxCycle = overview?.direct_measurements.total_valid_cycles ?? currentBatteryMeta?.valid_cycles ?? 100;

  // Wait for the current cycle API frame to finish rendering before scheduling the next frame.
  useEffect(() => {
    if (!playing || cycleLoading) return;
    const cur = cycleIdx ?? maxCycle;
    if (cur >= maxCycle) {
      setPlaying(false);
      return;
    }
    const t = setTimeout(() => {
      setCycleIdx((c) => Math.min(maxCycle, (c ?? 1) + playStep));
    }, 450);
    return () => clearTimeout(t);
  }, [playing, cycleLoading, cycleIdx, maxCycle, playStep]);

  const togglePlay = useCallback(() => {
    if (playing) {
      setPlaying(false);
      return;
    }
    const cur = cycleIdx ?? maxCycle;
    if (cur >= maxCycle) {
      setCycleIdx(1);
    }
    setPlaying(true);
  }, [playing, cycleIdx, maxCycle]);

  return (
    <>
      <main className="mx-auto flex w-full max-w-[1680px] flex-col gap-3 px-4 py-4 sm:px-6 print:hidden">
        <Header
          view={view}
          onView={setView}
          maintStatus={pred?.maintenance.status ?? null}
          online={online}
        />

        {error ? (
          <div role="alert" className="card flex flex-wrap items-center gap-3 border-coral-line bg-coral-bg px-4 py-3 text-sm text-coral-fg">
            <WifiOff size={16} aria-hidden />
            <span className="flex-1">
              Backend unreachable at <code className="font-mono text-[13px]">{API_BASE}</code>. Start it with{" "}
              <code className="font-mono text-[13px]">uvicorn backend.main:app --port 8000</code> from the repo root. Retrying every {RETRY_MS / 1000} s.
            </span>
            <button
              type="button"
              onClick={() => setRetryTick((n) => n + 1)}
              className="flex items-center gap-1.5 rounded-[6px] border border-coral-line bg-surface px-3 py-1.5 text-[13px] font-medium text-coral-fg"
            >
              <RefreshCw size={14} aria-hidden /> Retry now
            </button>
          </div>
        ) : null}

        {view === "live" ? (
          <>
            <ControlBar
              batteries={batteries}
              selectedId={selectedId}
              onSelectId={(id) => {
                setPlaying(false);
                setSelectedId(id);
                setCycleIdx(undefined);
              }}
              cycleIdx={cycleIdx ?? null}
              maxCycle={maxCycle}
              onCycleIdx={(c) => {
                setPlaying(false);
                setCycleIdx(c);
              }}
              playing={playing}
              onTogglePlay={togglePlay}
              playStep={playStep}
              onPlayStep={setPlayStep}
              horizonCycles={horizonCycles}
              onHorizonCycles={setHorizonCycles}
              onExport={exportReport}
            />
            <BatteryOverview overview={overview} />
            <CellHealthGrid
              batteries={batteries}
              selectedId={selectedId}
              onSelect={(id) => {
                setPlaying(false);
                setSelectedId(id);
                setCycleIdx(undefined);
              }}
            />
            <HealthForecastGrid pred={pred} />
            <PhysicsAndPrognosticsPanel physics={physics} />
            <OperationalForecasts pred={pred} />
            <DegradationCharts history={history} selectedCycle={overview?.selected_cycle_idx ?? cycleIdx ?? null} />
            <AutoencoderXaiAndPackPanel
              physics={physics}
              batteryId={selectedId}
              cycleIdx={overview?.selected_cycle_idx ?? cycleIdx}
            />
            <DiagnosticsPanel pred={pred} />
            <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
              <MaintenancePanel pred={pred} />
              <MissionReadiness overview={overview} pred={pred} />
            </div>
            <NlpIntelligence pred={pred} />
          </>
        ) : view === "pack" ? (
          <PackMatrixView
            batteries={batteries}
            selectedId={selectedId}
            onSelectId={(id) => {
              setPlaying(false);
              setSelectedId(id);
              setCycleIdx(undefined);
            }}
            cycleIdx={cycleIdx ?? overview?.selected_cycle_idx}
            maxCycle={maxCycle}
            onCycleIdx={(c) => {
              setPlaying(false);
              setCycleIdx(c);
            }}
          />
        ) : view === "compare" ? (
          <BatteryComparison
            batteries={batteries}
            selectedId={selectedId}
            onInspectBattery={(id) => {
              setPlaying(false);
              setSelectedId(id);
              setCycleIdx(undefined);
              setView("live");
            }}
          />
        ) : (
          <ModelPerformance
            perf={perf}
            error={perfError}
            onRetry={() => {
              setPerfError(null);
              setPerfTick((n) => n + 1);
            }}
          />
        )}

        <Footer />
      </main>

      <InspectionReport overview={overview} pred={pred} generatedAt={reportTime} />
    </>
  );
}
