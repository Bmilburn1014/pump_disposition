"""Waveform metrics and automatic valid/invalid disposition."""

from __future__ import annotations

import numpy as np

from .hi_tables import fluctuation_limit_pct
from .models import Flag, TestPoint, TestSession, Waveform


# When |mean| is tiny (vacuum suction near 0 psig) a raw % of mean is meaningless.
# Floors are in the channel's native unit and only kick in near zero.
_DENOM_FLOOR = {
    "suction_pressure": 8.0,
    "discharge_pressure": 8.0,
    "flow": 20.0,
    "speed": 100.0,
    "power": 2.0,
    "torque": 5.0,
    "temperature": 5.0,
}


def waveform_metrics(wf: Waveform, logical: str | None = None) -> dict[str, float]:
    y = np.asarray(wf.y, dtype=float)
    finite = y[np.isfinite(y)]
    n = float(y.size)
    n_bad = float(y.size - finite.size)
    empty = {
        "n": n,
        "n_bad": n_bad,
        "mean": float("nan"),
        "std": float("nan"),
        "min": float("nan"),
        "max": float("nan"),
        "pp": float("nan"),
        "amp_pct": float("nan"),
        "cv_pct": float("nan"),
        "drift_pct": float("nan"),
        "flat_frac": 1.0,
        "spike_frac": 0.0,
        "hf_ratio": float("nan"),
    }
    if finite.size == 0:
        return empty

    mean = float(np.mean(finite))
    std = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
    mn, mx = float(np.min(finite)), float(np.max(finite))
    pp = mx - mn
    p_lo, p_hi = np.percentile(finite, [2.5, 97.5])
    amp = 0.5 * float(p_hi - p_lo)
    floor = _DENOM_FLOOR.get(logical or wf.name, 0.0)
    denom = max(abs(mean), floor, 1e-9)
    amp_pct = 100.0 * amp / denom
    cv_pct = 100.0 * std / denom

    x = np.arange(finite.size, dtype=float)
    slope = float(np.polyfit(x, finite, 1)[0]) if finite.size > 3 else 0.0
    drift = slope * (finite.size - 1)
    drift_pct = 100.0 * abs(drift) / denom

    rounded = np.round(finite, 6)
    unique_frac = float(np.unique(rounded).size) / float(finite.size)
    flat_frac = 1.0 - unique_frac

    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med))) * 1.4826
    scale = mad if mad > 1e-12 else (std if std > 1e-12 else 1.0)
    spike_frac = float(np.mean(np.abs(finite - med) > 6.0 * scale))

    hf_ratio = float("nan")
    if finite.size >= 128:
        centered = finite - mean
        spec = np.abs(np.fft.rfft(centered)) ** 2
        freqs = np.fft.rfftfreq(finite.size, d=1.0 / (wf.sample_rate_hz or 200.0))
        low = float(spec[(freqs >= 0.2) & (freqs < 5.0)].sum()) + 1e-18
        high = float(spec[(freqs >= 20.0) & (freqs < 80.0)].sum())
        hf_ratio = high / low

    return {
        "n": n,
        "n_bad": n_bad,
        "mean": mean,
        "std": std,
        "min": mn,
        "max": mx,
        "pp": pp,
        "amp_pct": amp_pct,
        "cv_pct": cv_pct,
        "drift_pct": drift_pct,
        "flat_frac": flat_frac,
        "spike_frac": spike_frac,
        "hf_ratio": hf_ratio,
    }


def _flag(
    code: str,
    severity: str,
    message: str,
    channel: str | None = None,
    value: float | None = None,
    limit: float | None = None,
) -> Flag:
    return Flag(code=code, severity=severity, message=message, channel=channel, value=value, limit=limit)


def assess_point(point: TestPoint, grade: str = "2B") -> TestPoint:
    flags: list[Flag] = []
    metrics: dict[str, dict[str, float]] = {}

    if not point.waveforms:
        flags.append(_flag("no_waveforms", "fail", "No waveform channels found for this point"))

    # LabVIEW pre-capture stability already computed by the DAQ (percent).
    daq_stab = {
        "flow": point.raw_meta.get("PreCaptureStability_Flow"),
        "suction_pressure": point.raw_meta.get("PreCaptureStability_Suction"),
        "discharge_pressure": point.raw_meta.get("PreCaptureStability_Discharge"),
        "power": point.raw_meta.get("PreCaptureStability_Power"),
    }
    for ch, val in daq_stab.items():
        if val is None:
            continue
        try:
            pct = float(val)
        except (TypeError, ValueError):
            continue
        if pct > 5.0:
            flags.append(_flag(
                "daq_stability",
                "warn" if pct <= 10.0 else "fail",
                f"{ch}: DAQ pre-capture stability {pct:.1f}%",
                ch, pct, 5.0,
            ))

    for name, wf in point.waveforms.items():
        m = waveform_metrics(wf, logical=name)
        metrics[name] = m

        if m["n_bad"] > 0:
            frac = m["n_bad"] / max(m["n"], 1.0)
            sev = "fail" if frac > 0.02 else "warn"
            flags.append(_flag("nan", sev, f"{name}: {m['n_bad']:.0f} non-finite samples", name, m["n_bad"]))

        if m["n"] < 20:
            flags.append(_flag("short", "warn", f"{name}: only {m['n']:.0f} samples", name, m["n"], 20))

        if m["flat_frac"] > 0.98 or (m["std"] == 0 and m["n"] > 10):
            flags.append(_flag("flatline", "fail", f"{name}: appears stuck/flatlined", name, m["flat_frac"], 0.98))

        if m["spike_frac"] > 0.01:
            sev = "fail" if m["spike_frac"] > 0.05 else "warn"
            flags.append(
                _flag(
                    "spikes",
                    sev,
                    f"{name}: {100 * m['spike_frac']:.1f}% samples look like spikes",
                    name,
                    m["spike_frac"],
                    0.01,
                )
            )

        if m["drift_pct"] == m["drift_pct"] and m["drift_pct"] > 2.0:
            sev = "fail" if m["drift_pct"] > 5.0 else "warn"
            flags.append(
                _flag(
                    "drift",
                    sev,
                    f"{name}: mean drifted {m['drift_pct']:.1f}% over the window",
                    name,
                    m["drift_pct"],
                    2.0,
                )
            )

        limit = fluctuation_limit_pct(grade, name)
        if limit is not None and m["amp_pct"] == m["amp_pct"]:
            if m["amp_pct"] > limit:
                flags.append(
                    _flag(
                        "hi_fluctuation",
                        "fail",
                        f"{name}: fluctuation amplitude {m['amp_pct']:.2f}% exceeds HI/ISO grade {grade} limit {limit:.2f}%",
                        name,
                        m["amp_pct"],
                        limit,
                    )
                )
            elif m["amp_pct"] > 0.7 * limit:
                flags.append(
                    _flag(
                        "hi_fluctuation_near",
                        "warn",
                        f"{name}: fluctuation amplitude {m['amp_pct']:.2f}% is near the {limit:.2f}% limit",
                        name,
                        m["amp_pct"],
                        limit,
                    )
                )

    ps = metrics.get("suction_pressure")
    pd = metrics.get("discharge_pressure")
    q = metrics.get("flow")
    n = metrics.get("speed")
    pwr = metrics.get("power") or metrics.get("torque")

    if ps and ps["hf_ratio"] == ps["hf_ratio"] and ps["hf_ratio"] > 25.0:
        flags.append(
            _flag(
                "cavitation_hf",
                "warn",
                f"Suction pressure high-frequency band is elevated "
                f"(20-80 Hz / 0.2-5 Hz = {ps['hf_ratio']:.1f}); possible cavitation",
                "suction_pressure",
                ps["hf_ratio"],
                25.0,
            )
        )
    if ps and q and ps["amp_pct"] == ps["amp_pct"] and q["amp_pct"] == q["amp_pct"]:
        if ps["amp_pct"] > 4.0 and q["amp_pct"] > 3.0:
            flags.append(
                _flag(
                    "instability",
                    "warn",
                    "Suction pressure and flow both unsteady — possible recirculation / system hunt",
                )
            )
    if n and n["amp_pct"] == n["amp_pct"] and n["amp_pct"] > 1.5:
        flags.append(_flag("speed_hunt", "warn", f"Speed wandering {n['amp_pct']:.2f}% amplitude", "speed", n["amp_pct"]))

    if pwr and q and pwr["mean"] > 0 and q["mean"] is not None and abs(q["mean"]) < 1e-6:
        flags.append(_flag("implausible", "warn", "Power/torque present near zero flow — check shutoff procedure"))

    if pd and ps and pd["mean"] == pd["mean"] and ps["mean"] == ps["mean"]:
        if pd["mean"] < ps["mean"]:
            flags.append(_flag("head_sign", "fail", "Discharge pressure mean is below suction — sensor swap or zero error?"))

    fails = [f for f in flags if f.severity == "fail"]
    point.waveform_metrics = metrics
    point.validity.flags = flags
    point.validity.auto_valid = len(fails) == 0
    if not point.validity.auto_valid and point.validity.user_valid is None:
        point.reduced.include_in_curve = False
    return point


def assess_session(session: TestSession) -> TestSession:
    grade = session.stand.acceptance_grade or "2B"
    session.points = [assess_point(p, grade=grade) for p in session.points]
    return session


def overlay_limits(mean: float, limit_pct: float | None) -> tuple[float, float] | None:
    if limit_pct is None or not np.isfinite(mean) or abs(mean) < 1e-15:
        return None
    amp = abs(mean) * limit_pct / 100.0
    return mean - amp, mean + amp
