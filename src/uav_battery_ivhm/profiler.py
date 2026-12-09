"""Embedded Latency, CPU Load, and RAM Footprint Profiler for uav_battery_ivhm."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from uav_battery_ivhm.daq_reader import DAQFrame, DAQReader
from uav_battery_ivhm.engine import IVHMEngine


def _get_process_rss_mb() -> float:
    """Read current process Resident Set Size (RSS) in MB without mandatory psutil."""
    if sys.platform.startswith("win"):
        try:
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(float(counters.WorkingSetSize) / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    else:
        try:
            with open("/proc/self/statm", "r", encoding="utf-8") as fh:
                pages = int(fh.read().split()[1])
                return round((pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    return 0.0


def generate_synthetic_flight_df(
    n_steps: int = 500,
    n_cells: int = 6,
    n_temps: int = 4,
    dt_s: float = 0.1,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic multi-rate UAV flight telemetry DataFrame for benchmarking."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=float) * dt_s
    # Throttle current profile: cruise 2.2 A and climb bursts 4.2 A (healthy within 10 A pack limit)
    i_pack = 2.2 + 2.0 * ((np.arange(n_steps) // 40) % 2) + rng.normal(0.0, 0.02, n_steps)
    # Physically consistent OCV(SoC) - I * R0 (0.085 Ohm matches configs/battery_pack.yaml)
    ah_used = np.cumsum(np.maximum(i_pack, 0.0)) * (dt_s / 3600.0)
    soc_true = np.clip(0.95 - ah_used / 2.0, 0.05, 1.0)
    ocv_approx = 3.30 + 0.88 * soc_true
    v_base = ocv_approx - 0.085 * i_pack

    data: dict[str, Any] = {
        "timestamp_s": t,
        "Ipack": np.round(i_pack, 4),
        "Tfet": np.round(28.0 + 0.006 * t + 0.6 * i_pack, 2),
        "Tamb": np.full(n_steps, 25.0),
        "BAL_STAT": np.zeros(n_steps, dtype=int),
        "FAULT_REG": np.zeros(n_steps, dtype=int),
        "cycle_idx": np.ones(n_steps, dtype=int),
    }
    for c in range(1, n_cells + 1):
        vc = v_base - 0.0015 * (c - 1) + rng.normal(0.0, 0.0005, n_steps)
        data[f"Vc{c}"] = np.round(vc, 5)
    data["Vpack"] = np.round(sum(data[f"Vc{c}"] for c in range(1, n_cells + 1)), 4)

    for k in range(1, n_temps + 1):
        tc = 25.0 + 0.008 * t + 0.15 * (k - 1) + rng.normal(0.0, 0.002, n_steps)
        data[f"Tc{k}"] = np.round(tc, 3)

    return pd.DataFrame(data)


class LatencyProfiler:
    """Benchmarks IVHMEngine.step() latency, CPU load, and memory footprint."""

    def __init__(self, engine: IVHMEngine) -> None:
        self.engine = engine

    def run(
        self,
        frames: list[DAQFrame] | None = None,
        n_steps: int = 500,
        warmup_steps: int = 20,
        n_cells: int = 6,
        n_temps: int = 4,
    ) -> dict[str, Any]:
        if frames is None:
            df = generate_synthetic_flight_df(
                n_steps=n_steps + warmup_steps,
                n_cells=n_cells,
                n_temps=n_temps,
            )
            reader = DAQReader(mode="replay", source=df)
            all_frames = list(reader.stream())
        else:
            all_frames = frames

        self.engine.reset()
        warm_n = min(warmup_steps, max(0, len(all_frames) - 1))
        for f in all_frames[:warm_n]:
            self.engine.step(f)

        # Reset stats after warmup so cold JIT/cache effects don't skew steady-state numbers
        self.engine._step_latencies_ms.clear()
        for lst in self.engine._stage_latencies_ms.values():
            lst.clear()

        rss_before_mb = _get_process_rss_mb()
        wall_0 = time.perf_counter_ns()
        cpu_0 = time.process_time_ns()

        measured_frames = all_frames[warm_n:]
        for f in measured_frames:
            self.engine.step(f)

        cpu_1 = time.process_time_ns()
        wall_1 = time.perf_counter_ns()
        rss_after_mb = _get_process_rss_mb()
        stats = self.engine.get_latency_stats()

        # Measure peak Python heap allocation separately so tracemalloc does not inflate step latency
        tracemalloc.start()
        for f in measured_frames[: min(30, len(measured_frames))]:
            self.engine.step(f)
        _, peak_trace_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        wall_total_ms = (wall_1 - wall_0) / 1e6
        cpu_total_ms = (cpu_1 - cpu_0) / 1e6
        n_measured = max(len(measured_frames), 1)
        cpu_ms_per_step = cpu_total_ms / n_measured
        cpu_util_pct = (cpu_total_ms / max(wall_total_ms, 1e-6)) * 100.0

        p99_ms = float(stats.get("p99_ms", 0.0))
        return {
            **stats,
            "warmup_steps": warm_n,
            "n_cells": len(measured_frames[0].cell_voltages_v) if measured_frames else n_cells,
            "wall_total_ms": round(wall_total_ms, 2),
            "cpu_total_ms": round(cpu_total_ms, 2),
            "cpu_ms_per_step": round(cpu_ms_per_step, 4),
            "cpu_utilization_pct": round(cpu_util_pct, 1),
            "rss_before_mb": rss_before_mb,
            "rss_after_mb": rss_after_mb,
            "peak_tracemalloc_mb": round(peak_trace_bytes / (1024.0 * 1024.0), 3),
            "realtime_budget_check": {
                "10hz_100ms_ok": p99_ms < 100.0,
                "50hz_20ms_ok": p99_ms < 20.0,
                "headroom_50hz_pct": round(max(0.0, (20.0 - p99_ms) / 20.0 * 100.0), 1),
            },
        }


def profile_engine(
    config_path: str | Path | None = None,
    n_steps: int = 500,
    warmup_steps: int = 20,
    n_cells: int = 6,
    n_temps: int = 4,
) -> dict[str, Any]:
    """Instantiate IVHMEngine and run steady-state latency/CPU/RAM profiling."""
    engine = IVHMEngine(config_path=config_path, enable_profiling=True)
    profiler = LatencyProfiler(engine)
    return profiler.run(
        n_steps=n_steps,
        warmup_steps=warmup_steps,
        n_cells=n_cells,
        n_temps=n_temps,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile uav_battery_ivhm IVHMEngine.step() latency & RAM.")
    parser.add_argument("--config", type=str, default=None, help="Path to battery_pack.yaml")
    parser.add_argument("--steps", type=int, default=500, help="Number of measured frames")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup frames before timing")
    parser.add_argument("--cells", type=int, default=6, help="Number of series cells")
    parser.add_argument("--temps", type=int, default=4, help="Number of temperature sensors")
    args = parser.parse_args()

    report = profile_engine(
        config_path=args.config,
        n_steps=args.steps,
        warmup_steps=args.warmup,
        n_cells=args.cells,
        n_temps=args.temps,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
