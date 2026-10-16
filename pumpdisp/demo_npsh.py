"""Synthetic NPSH Type-I suction-throttle sweep in the factory TDMS layout.

Used when a real NPSH TDMS is not available. The 3% head-drop points are
planted at known NPSHA values so the interpolator can be checked.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from nptdms import ChannelObject, TdmsWriter

from .pipeline import analyze_file, export_analyzed

# Four flows around the 2.5PVF8 design point. NPSH3 planted (ft):
#   75 gpm → 8.5 ft, 110 → 10.5, 150 → 13.0, 180 → 16.5
FLOWS_GPM = np.array([75.0, 110.0, 150.0, 180.0])
HEAD0_FT = np.array([52.0, 40.0, 28.0, 18.5])
NPSH3_FT = np.array([8.5, 10.5, 13.0, 16.5])
NPSHA_GRID = np.array([35.0, 28.0, 22.0, 16.0, 12.0, 9.0, 6.5])


def _npsha_to_ps_psig(npsha_ft: float) -> float:
    """Invert NPSHA ≈ (Psg + Patm - Pv) * 2.3087 with Z≈0, V≈0, 68 F water."""
    patm = 14.696
    pv = 0.339  # psia at 68 F
    return npsha_ft / 2.3087 - patm + pv


def _wave(mean: float, n: int = 500, fs: float = 100.0, noise: float = 0.003, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return mean * (1.0 + noise * rng.standard_normal(n))


def _head_at(npsha: float, h0: float, npsh3: float) -> float:
    """Flat head until near NPSH3, then a 3% drop exactly at npsh3, steeper after."""
    if npsha >= npsh3 + 4.0:
        return h0
    if npsha >= npsh3:
        # linear from h0 at npsh3+4 to 0.97 h0 at npsh3
        t = (npsh3 + 4.0 - npsha) / 4.0
        return h0 * (1.0 - 0.03 * t)
    # below NPSH3: additional drop
    extra = min(0.12, 0.04 * (npsh3 - npsha))
    return h0 * (0.97 - extra)


def write_npsh_tdms(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    shop_params = [
        ("CUSTOMER NAME", "VALIDATION TESTING ENGINEERING"),
        ("MODEL", "2.5PVF8"),
        ("Pump Model", "2.5PVF8"),
        ("ORDER NUMBER", "100014749170"),
        ("TEST TYPE", "npsh"),
        ("TEST STANDARD", "HI 14.6"),
        ("DESIGN FLOW 1", "150.000"),
        ("DESIGN BOWL TDH 1", "48.000"),
        ("DESIGN RPM 1", "3520.000"),
        ("DESIGN BOWL HP 1", "7.000"),
        ("DESIGN BOWL EFF 1", "78.000"),
        ("DESIGN NPSHR 1", "13.000"),
        ("DESIGN SG", "1.000"),
        ("DESIGN TEMP", "68.000"),
        ("TOTAL NUMBER OF STAGES", "1"),
        ("PLOT RPM", "3520"),
        ("PLOTTING FLOW RATE UNITS", "GPM"),
        ("PLOTTING PRESSURE UNITS", "FT"),
        ("PLOTTING POWER UNITS", "HP"),
        ("NUMBER OF NPSH BOWL STAGES", "1"),
        ("NPSH EXPONENT", "2.0"),
    ]

    channels: list[ChannelObject] = [
        ChannelObject("ShopTech", "Procedure", np.array(["LabViewGetFactoryTest"] * len(shop_params), dtype=object)),
        ChannelObject("ShopTech", "Parameter", np.array([p[0] for p in shop_params], dtype=object)),
        ChannelObject("ShopTech", "Value", np.array([p[1] for p in shop_params], dtype=object)),
    ]

    point_i = 0
    n, fs = 500, 100.0
    for fi, q in enumerate(FLOWS_GPM):
        h0 = HEAD0_FT[fi]
        n3 = NPSH3_FT[fi]
        for ni, npsha in enumerate(NPSHA_GRID):
            point_i += 1
            h = _head_at(npsha, h0, n3)
            ps = _npsha_to_ps_psig(npsha)
            pd = ps + h / 2.3087
            power_hp = (q * h * 1.0) / (3960.0 * 0.62)
            power_kw = power_hp * 0.7457
            gid = f"TestPoints/Point_{point_i:03d}"
            seed = 100 * fi + ni
            pairs = {
                "FLOW": (_wave(q, n, fs, 0.002, seed), "gpm"),
                "SUCTION_PRESSURE": (_wave(ps, n, fs, 0.004, seed + 1), "psi"),
                "DISCHARGE_PRESSURE": (_wave(pd, n, fs, 0.003, seed + 2), "psi"),
                "TDH": (_wave(h / 2.3087, n, fs, 0.002, seed + 3), "psi"),
                "POWER": (_wave(power_kw, n, fs, 0.004, seed + 4), "kw"),
                "VALVE_FEEDBACK": (_wave(20.0 + ni * 10.0, n, fs, 0.002, seed + 5), "% Open"),
            }
            for name, (arr, unit) in pairs.items():
                channels.append(
                    ChannelObject(
                        gid,
                        name,
                        arr,
                        properties={"unit_string": unit, "Unit": unit, "SampleRate": str(fs)},
                    )
                )

    with TdmsWriter(str(path)) as writer:
        # Group-level properties are written via a dummy channel-less segment
        # by attaching them on the first channel of that group.
        writer.write_segment(channels)

    return path


def make_npsh_demo(tdms_path: str | Path | None = None, xlsx_path: str | Path | None = None):
    tdms_path = Path(tdms_path or "/home/workdir/artifacts/TDMS_npsh_demo.tdms")
    xlsx_path = Path(xlsx_path or "/home/workdir/artifacts/pump_disposition/TDMS_npsh_demo_disposition.xlsx")
    write_npsh_tdms(tdms_path)
    session = analyze_file(tdms_path)
    session.stand.test_type = "npsh"
    session.stand.pump_family = "vertical_turbine"
    export_analyzed(session, xlsx_path)
    return session, tdms_path, xlsx_path
