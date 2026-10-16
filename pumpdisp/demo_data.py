"""Synthetic closed-loop test session with a few planted faults."""

from __future__ import annotations

import numpy as np

from .ingest import default_stand, session_from_dict
from .models import PipeLossSpec, StandConfig


def make_demo_stand() -> StandConfig:
    stand = default_stand()
    stand.name = "Demo closed loop A"
    stand.acceptance_grade = "2B"
    stand.rated_speed_rpm = 1780.0
    stand.rated_flow = 400.0
    stand.rated_head = 120.0
    stand.rated_power = 35.0
    stand.rated_efficiency_pct = 72.0
    stand.specific_gravity = 1.0
    stand.suction = PipeLossSpec(
        inside_diameter=6.0,
        diameter_unit="in",
        length=4.0,
        length_unit="ft",
        fitting_k=0.5,
        darcy_f=0.018,
        elevation=0.0,
    )
    stand.discharge = PipeLossSpec(
        inside_diameter=4.0,
        diameter_unit="in",
        length=6.0,
        length_unit="ft",
        fitting_k=0.8,
        darcy_f=0.018,
        elevation=1.5,
        elevation_unit="ft",
    )
    return stand


def _wave(mean: float, n: int = 2000, fs: float = 200.0, noise: float = 0.004, drift: float = 0.0, spikes: int = 0, hf: float = 0.0, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    y = mean * (1.0 + noise * rng.standard_normal(n) + drift * np.linspace(0, 1, n))
    if hf:
        y = y + mean * hf * np.sin(2 * np.pi * 47.0 * t) * (1 + 0.3 * rng.standard_normal(n))
    if spikes:
        idx = rng.choice(n, size=spikes, replace=False)
        y[idx] *= rng.choice([0.2, 3.5], size=spikes)
    return {"t": t, "y": y, "unit": None, "fs": fs}


def make_demo_payload() -> dict:
    """Realistic-ish 8-point H-Q curve around 400 gpm / 120 ft / 1780 rpm."""
    # Q from near shutoff to runout
    flows = np.array([80, 160, 250, 330, 400, 470, 540, 600], dtype=float)
    # Typical falling head curve
    heads = 148 - 0.00012 * flows**2
    # Power rising, efficiency hump
    etas = 0.35 + 0.55 * (flows / 420) - 0.28 * (flows / 420) ** 2
    hyd_hp = flows * heads * 1.0 / 3960.0
    power_hp = hyd_hp / np.clip(etas, 0.25, 0.85)
    speed = np.full_like(flows, 1780.0)
    # Gauge pressures reconstructed roughly from head split
    # H ≈ (Pd-Ps)*2.31 + static + velocity — invert ignoring losses for generation
    ps = np.full_like(flows, -2.5)  # slight vacuum
    pd = ps + heads / 2.31

    points = []
    for i, q in enumerate(flows):
        seed = 10 + i
        kind = "ok"
        extra_meta = {}
        ps_w = _wave(ps[i], noise=0.004, seed=seed)
        pd_w = _wave(pd[i], noise=0.003, seed=seed + 1)
        q_w = _wave(q, noise=0.003, seed=seed + 2)
        n_w = _wave(speed[i], noise=0.0008, seed=seed + 3)
        p_w = _wave(power_hp[i], noise=0.003, seed=seed + 4)
        t_w = _wave(72.0, noise=0.002, seed=seed + 5)
        ps_w["unit"], pd_w["unit"] = "psi", "psi"
        q_w["unit"], n_w["unit"], p_w["unit"], t_w["unit"] = "gpm", "rpm", "hp", "F"

        if i == 1:
            kind = "unstable"
            q_w = _wave(q, noise=0.045, seed=seed + 2)  # hunting flow
            q_w["unit"] = "gpm"
            ps_w = _wave(ps[i], noise=0.05, seed=seed)
            ps_w["unit"] = "psi"
        if i == 3:
            kind = "cavitation"
            ps_w = _wave(ps[i] - 1.2, noise=0.03, hf=0.04, seed=seed)
            ps_w["unit"] = "psi"
            pd_w = _wave(pd[i] - 4.0, noise=0.02, seed=seed + 1)
            pd_w["unit"] = "psi"
        if i == 6:
            kind = "sensor_flatline"
            bad = _wave(pd[i], noise=0.0, seed=seed + 1)
            bad["y"] = np.full_like(bad["y"], bad["y"][0])
            bad["unit"] = "psi"
            pd_w = bad
        if i == 7:
            kind = "drift"
            q_w = _wave(q, noise=0.008, drift=0.08, seed=seed + 2)
            q_w["unit"] = "gpm"

        extra_meta["planted_fault"] = kind
        points.append(
            {
                "point_id": f"TP{i+1:02d}",
                "throttle": f"{int(100*q/600)}%",
                "planted_fault": kind,
                "waveforms": {
                    "suction_p": ps_w,
                    "discharge_p": pd_w,
                    "flow_rate": q_w,
                    "rpm": n_w,
                    "shaft_power": p_w,
                    "fluid_temp": t_w,
                },
            }
        )

    return {
        "customer": "Demo Pulp & Paper",
        "so_number": "SO-10422",
        "model": "8x6-13",
        "serial": "P-77821",
        "impeller_dia": "12.875 in",
        "tester": "A. Rivera",
        "test_date": "2026-09-14",
        "rated_speed": 1780,
        "comments": "Demo file — not a real pump",
        "points": points,
    }


def make_demo_session():
    return session_from_dict(make_demo_payload(), stand=make_demo_stand(), source="demo://synthetic")
