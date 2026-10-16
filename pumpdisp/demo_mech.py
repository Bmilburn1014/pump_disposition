"""Synthetic mechanical-run session at 100% Q (optional 80/120)."""

from __future__ import annotations

from datetime import datetime, timedelta
import math

import numpy as np

from .ingest import session_from_dict
from .models import StandConfig
from .pipeline import analyze


def _wave(mean: float, n: int = 400, noise: float = 0.04, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return mean + noise * abs(mean) * rng.standard_normal(n)


def _vib(rms: float, rpm: float = 3520.0, fs: float = 5000.0, seconds: float = 0.2, seed: int = 0) -> np.ndarray:
    """Zero-mean 1× running-speed sine whose RMS equals `rms` in/s."""
    n = max(64, int(fs * seconds))
    t = np.arange(n) / fs
    amp = rms * math.sqrt(2.0)
    rng = np.random.default_rng(seed)
    y = amp * np.sin(2.0 * np.pi * (rpm / 60.0) * t)
    y += 0.15 * rms * rng.standard_normal(n)
    y -= y.mean()
    scale = rms / max(np.sqrt(np.mean(y * y)), 1e-12)
    return y * scale


def make_mech_session(stations=(1.0,), minutes: float = 12.0, plant_fault: bool = True):
    stand = StandConfig(
        name="Demo mechanical stand",
        pump_family="end_suction",
        test_type="mechanical_run",
        rated_flow=150.0,
        rated_head=48.0,
        rated_speed_rpm=3520.0,
        rated_power=7.0,
        mech_required_stations=list(stations),
        mech_required_minutes=10.0,
        vib_limit_ips=0.15,
        bearing_temp_max_f=180.0,
        bearing_temp_rise_f=70.0,
    )
    t0 = datetime(2026, 9, 15, 8, 0, 0)
    snaps_per = 8
    dt = (minutes * 60.0) / snaps_per
    points = []
    pid = 0
    for frac in stations:
        q = 150.0 * frac
        for s in range(snaps_per):
            pid += 1
            elapsed = (len(stations) * 0 + list(stations).index(frac) * snaps_per + s) * dt
            ts = t0 + timedelta(seconds=elapsed)
            # Vib rises slightly with time; plant a spike on last 100% snap
            base = 0.08 + 0.01 * (frac != 1.0)
            if plant_fault and abs(frac - 1.0) < 1e-9 and s == snaps_per - 1:
                base = 0.22
            temp = 95.0 + 0.8 * s + (8.0 if frac > 1.0 else 0.0)
            if plant_fault and frac > 1.05 and s > snaps_per - 3:
                temp = 188.0
            points.append({
                "point_id": f"MR{pid:02d}",
                "PointStart": ts.strftime("%Y-%m-%dT%H:%M:%S"),
                "PointDuration": dt,
                "flow": {"y": _wave(q, seed=pid), "unit": "gpm", "fs": 100},
                "speed": {"y": _wave(3520, noise=0.002, seed=pid + 3), "unit": "rpm", "fs": 100},
                "suction_pressure": {"y": _wave(2.0, seed=pid + 4), "unit": "psi", "fs": 100},
                "discharge_pressure": {"y": _wave(20.0, seed=pid + 5), "unit": "psi", "fs": 100},
                "power": {"y": _wave(1.2, seed=pid + 6), "unit": "kw", "fs": 100},
                "vib_x": {"y": _vib(base, seed=pid + 10), "unit": "in/s", "fs": 5000},
                "vib_y": {"y": _vib(base * 0.85, seed=pid + 11), "unit": "in/s", "fs": 5000},
                "vib_z": {"y": _vib(base * 0.55, seed=pid + 12), "unit": "in/s", "fs": 5000},
                "bearing_temp": {"y": _wave(temp, noise=0.01, seed=pid + 20), "unit": "F", "fs": 10},
                "casing_temp": {"y": _wave(temp - 6.0, noise=0.01, seed=pid + 21), "unit": "F", "fs": 10},
            })
    session = session_from_dict({"points": points, "test_type": "mechanical_run"}, stand=stand)
    session.stand.test_type = "mechanical_run"
    session.source_path = "demo-mechanical"
    return analyze(session)
