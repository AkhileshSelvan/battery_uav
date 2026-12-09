"""Comprehensive pytest suite for installable uav_battery_ivhm package."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import uav_battery_ivhm
from uav_battery_ivhm import DAQFrame, DAQReader, IVHMEngine, LatencyProfiler, profile_engine
from uav_battery_ivhm.profiler import generate_synthetic_flight_df
from tests.fault_injector import (
    inject_cooling_duct_blockage,
    inject_current_sensor_offset,
    inject_high_resistance_tab,
    inject_soft_internal_short,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PACK_CONFIG = REPO_ROOT / "configs" / "battery_pack.yaml"


def test_package_exports_and_version() -> None:
    assert hasattr(uav_battery_ivhm, "__version__")
    assert DAQReader is not None
    assert IVHMEngine is not None
    assert LatencyProfiler is not None


def test_daq_reader_replay_csv_and_parquet(tmp_path: Path) -> None:
    df = generate_synthetic_flight_df(n_steps=60, n_cells=6, n_temps=4, dt_s=0.1)
    # Test mV/mA normalization + missing temp channel hold + non-monotonic timestamp QC
    df_mv = df.copy()
    for c in range(1, 7):
        df_mv[f"Vc{c}"] = df_mv[f"Vc{c}"] * 1000.0
    df_mv["Vpack"] = df_mv["Vpack"] * 1000.0
    df_mv.loc[5:8, "Tc2"] = np.nan
    df_mv.loc[10, "timestamp_s"] = df_mv.loc[9, "timestamp_s"] - 0.05  # out-of-order ts

    csv_path = tmp_path / "flight_log_01.csv"
    pq_path = tmp_path / "flight_log_01.parquet"
    df_mv.to_csv(csv_path, index=False)
    df_mv.to_parquet(pq_path, index=False)

    for src in (csv_path, pq_path):
        reader = DAQReader(
            mode="replay",
            source=src,
            replay_speed=10.0,
            ring_buffer_seconds=5.0,
            staleness_timeout_s=0.75,
            lowpass_alpha=0.5,
        )
        frames = list(reader.stream())
        assert len(frames) == 60
        assert all(isinstance(f, DAQFrame) for f in frames)
        assert 3.0 <= frames[0].cell_voltages_v[0] <= 4.3
        assert len(frames[0].cell_voltages_v) == 6
        assert reader.qc_stats["flagged_non_monotonic"] >= 1
        assert "NON_MONOTONIC_TS" in frames[10].qc_flags
        # Ring buffer retains last <= 5.0 seconds of frames
        rb = reader.get_ring_buffer()
        assert len(rb) > 0
        assert (rb[-1].timestamp_s - rb[0].timestamp_s) <= 5.0 + 1e-6


def test_daq_reader_replay_speed_pacing(tmp_path: Path) -> None:
    df = generate_synthetic_flight_df(n_steps=6, n_cells=4, n_temps=2, dt_s=0.05)
    csv_path = tmp_path / "paced.csv"
    df.to_csv(csv_path, index=False)

    t0 = time.perf_counter()
    reader = DAQReader(mode="replay", source=csv_path, replay_speed=10.0, pace=True)
    frames = list(reader.stream())
    elapsed = time.perf_counter() - t0
    assert len(frames) == 6
    # 5 intervals * 0.05s / 10x = 0.025s
    assert elapsed >= 0.015


def test_daq_reader_live_queue_and_staleness_watchdog() -> None:
    reader = DAQReader(
        mode="live",
        transport="queue",
        staleness_timeout_s=0.12,
        hard_timeout_s=0.25,
        ring_buffer_seconds=5.0,
    )
    reader.push_frame({"timestamp_s": 0.1, "Vc1": 3.9, "Vc2": 3.9, "Vc3": 3.9, "Vc4": 3.9, "Ipack": 4.0, "Tc1": 25.0})
    reader.push_frame({"timestamp_s": 0.2, "Vc1": 3.89, "Vc2": 3.89, "Vc3": 3.89, "Vc4": 3.89, "Ipack": 4.0, "Tc1": 25.1})

    # Read 2 live packets + 1 watchdog stale timeout frame
    frames = list(reader.stream(max_frames=3))
    assert len(frames) == 3
    assert not frames[0].stale
    assert not frames[1].stale
    assert frames[2].stale
    assert "DAQ_STALE" in frames[2].qc_flags


def test_daq_reader_live_udp_stream() -> None:
    # Bind ephemeral port 0 first to find an available UDP port, then hand to DAQReader
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    udp_port = probe.getsockname()[1]
    probe.close()

    reader = DAQReader(
        mode="live",
        transport="udp",
        host="127.0.0.1",
        udp_port=udp_port,
        staleness_timeout_s=0.5,
    )

    def sender() -> None:
        time.sleep(0.05)
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for i in range(4):
            pkt = json.dumps({
                "timestamp_s": 0.1 * (i + 1),
                "Vc1": 3.95 - 0.01 * i,
                "Vc2": 3.95 - 0.01 * i,
                "Vc3": 3.95 - 0.01 * i,
                "Vc4": 3.95 - 0.01 * i,
                "Ipack": 5.0,
                "Tc1": 26.0,
                "Tc2": 26.2,
            }).encode("utf-8")
            tx.sendto(pkt, ("127.0.0.1", udp_port))
            time.sleep(0.02)
        tx.close()

    th = threading.Thread(target=sender, daemon=True)
    th.start()
    frames = list(reader.stream(max_frames=4))
    th.join(timeout=2.0)
    assert len(frames) == 4
    assert not any(f.stale for f in frames)


def test_ivhm_engine_step_nominal_end_to_end() -> None:
    df = generate_synthetic_flight_df(n_steps=40, n_cells=6, n_temps=4, dt_s=0.2)
    daq = DAQReader(mode="replay", source=df)
    ivhm = IVHMEngine(config_path=PACK_CONFIG)

    outputs = [ivhm.step(frame) for frame in daq.stream()]
    assert len(outputs) == 40
    last = outputs[-1]

    # Verify JSON-serializable output structure matching Section 3.4 & 6.3
    serialized = json.dumps(last)
    assert isinstance(serialized, str)
    assert last["go_nogo"] == "GO"
    assert last["status"] == "green"
    assert 0.0 <= last["pack"]["soc_ekf_pct"] <= 100.0
    assert last["pack"]["sop_discharge_kw"] > 0.0
    assert 0.0 <= last["soh"]["soh_combined_pct"] <= 105.0
    assert last["rul"]["rul_lower_95_cycles"] <= last["rul"]["rul_median_cycles"] <= last["rul"]["rul_upper_95_cycles"]
    assert len(last["cells"]) == 6
    assert last["timing_ms"]["total_step_ms"] > 0.0


def test_synthetic_fault_scenarios_detection() -> None:
    # 1. Soft internal short / chronic self-discharge on Cell #3 (rest phase)
    df_rest = generate_synthetic_flight_df(n_steps=80, n_cells=6, n_temps=4, dt_s=0.2)
    df_rest["Ipack"] = 0.05  # resting
    df_short = inject_soft_internal_short(df_rest, target_cell=3, parasitic_drop_v=0.08, start_frac=0.2)
    ivhm1 = IVHMEngine(config_path=PACK_CONFIG)
    out1 = [ivhm1.step(f) for f in DAQReader(mode="replay", source=df_short).stream()][-1]
    assert out1["status"] in ("amber", "red")
    assert "DV_AMBER" in out1["fault_flags"] or "BAL_CHRONIC_AMBER" in out1["fault_flags"]

    # 2. High-resistance tab / weld fatigue on Cell #5 during throttle climb bursts
    df_step = generate_synthetic_flight_df(n_steps=100, n_cells=6, n_temps=4, dt_s=0.2)
    df_res = inject_high_resistance_tab(df_step, target_cell=5, r_multiplier=1.6, base_r0_ohm=0.085, start_frac=0.2)
    ivhm2 = IVHMEngine(config_path=PACK_CONFIG)
    outs2 = [ivhm2.step(f) for f in DAQReader(mode="replay", source=df_res, lowpass_alpha=0.5).stream()]
    assert any(
        ("DCIR_AMBER" in o["fault_flags"] or "DCIR_RED" in o["fault_flags"])
        for o in outs2
    )

    # 3. Cooling duct blockage (+0.5 degC/min ramp on Tc2) -> 15 min flight gives +7.5 degC spread
    df_therm = generate_synthetic_flight_df(n_steps=90, n_cells=6, n_temps=4, dt_s=10.0)
    for k in range(1, 5):
        df_therm[f"Tc{k}"] = 25.0
    df_hot = inject_cooling_duct_blockage(df_therm, target_sensor=2, ramp_c_per_min=0.5, start_frac=0.1)
    ivhm3 = IVHMEngine(config_path=PACK_CONFIG)
    out3 = [ivhm3.step(f) for f in DAQReader(mode="replay", source=df_hot).stream()][-1]
    assert out3["pack"]["dt_pack_c"] >= 5.0
    assert "DT_AMBER" in out3["fault_flags"] or "DT_RED" in out3["fault_flags"]

    # 4. Current sensor zero-offset drift (+0.3 A bias during long idle/hover -> >15% SoC divergence)
    # Over 4000s (dt=20s, 200 steps): +0.3 A * 4000/3600 = 0.333 Ah -> 16.7% SoC drift on 2.0 Ah pack!
    df_idle = generate_synthetic_flight_df(n_steps=220, n_cells=6, n_temps=4, dt_s=20.0)
    df_idle["Ipack"] = 0.0
    for c in range(1, 7):
        df_idle[f"Vc{c}"] = 4.05  # true OCV stays constant at ~85% SoC while biased Ipack integrates drift
    df_idle["Vpack"] = 4.05 * 6
    df_drift = inject_current_sensor_offset(df_idle, bias_a=0.35, start_frac=0.05)
    ivhm4 = IVHMEngine(config_path=PACK_CONFIG)
    outs4 = [ivhm4.step(f) for f in DAQReader(mode="replay", source=df_drift).stream()]
    assert any(
        ("COULOMB_DRIFT_AMBER" in o["fault_flags"] or "COULOMB_DRIFT_RED" in o["fault_flags"])
        for o in outs4
    )


def test_latency_profiling_meets_realtime_budget() -> None:
    report = profile_engine(config_path=PACK_CONFIG, n_steps=200, warmup_steps=20, n_cells=6, n_temps=4)
    assert report["n_steps"] == 200
    assert report["mean_ms"] > 0.0
    assert report["p99_ms"] < 20.0, f"Expected p99 < 20 ms for 50 Hz readiness, got {report['p99_ms']} ms"
    assert report["realtime_budget_check"]["50hz_20ms_ok"] is True
    assert report["peak_tracemalloc_mb"] > 0.0
