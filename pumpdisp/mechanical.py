"""Mechanical-run disposition against HI 14.6 / HI 9.6.4.

Standard shop practice here: hold rated flow only (avoids recirculation).
80% and 120% of rated Q are optional paid stations.

Vibration is bearing-housing overall RMS velocity per HI 9.6.4.
Temperature is bearing metal vs a max and a rise-above-ambient limit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .models import TestSession
from .units import from_si_flow

# Logical channel names the TDMS mapper already accepts / will accept.
VIB_AXES = [
    ("vib_x", "X"),
    ("vib_y", "Y"),
    ("vib_z", "Z"),
]
TEMP_CHANS = [
    ("bearing_temp", "Bearing"),
    ("casing_temp", "Casing / bowl"),
    ("ambient_temp", "Ambient"),
]

# Factory POR overall RMS velocity, in/s. HI 9.6.4 tables vary by type;
# these are the shop defaults and are editable on the stand.
DEFAULT_VIB_OH_BB_IPS = 0.15  # factory, rigid, POR, OH/BB
DEFAULT_VIB_VS_IPS = 0.20     # factory VS at specified location
AOR_FACTOR = 1.30             # HI: AOR limit = 1.3 × POR


@dataclass
class MechStation:
    label: str
    q_frac: float
    q_mean: float | None
    duration_s: float
    n_points: int
    max_vib_ips: float | None
    max_temp_f: float | None
    vib_pass: bool | None
    temp_pass: bool | None
    point_ids: list[str] = field(default_factory=list)
    point_indices: list[int] = field(default_factory=list)


@dataclass
class MechSeries:
    t_s: list[float]
    y: list[float]
    label: str
    unit: str
    kind: str  # "vib" | "temp"
    indices: list = None


@dataclass
class MechAssessment:
    duration_s: float | None
    duration_ok: bool
    required_minutes: float
    required_stations: list[float]
    stations: list[MechStation]
    vib_limit_ips: float
    temp_max_f: float
    temp_rise_f: float
    ambient_f: float | None
    vib_series: list[MechSeries]
    temp_series: list[MechSeries]
    missing_sensors: list[str]
    purchase_list: list[str]
    intent_summary: str
    summary: str


def _parse_time(value) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text[:26], fmt)
        except ValueError:
            continue
    return None


def _wf_mean(point, logical: str) -> float | None:
    wf = point.waveforms.get(logical)
    if wf is None:
        return None
    y = np.asarray(wf.y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return None
    return float(np.mean(y))


def _wf_rms(point, logical: str) -> float | None:
    """Overall RMS of the AC part (HI 9.6.4 overall velocity)."""
    wf = point.waveforms.get(logical)
    if wf is None:
        return None
    y = np.asarray(wf.y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return None
    y = y - float(np.mean(y))
    return float(np.sqrt(np.mean(y * y)))


def vib_limit_ips(session: TestSession) -> float:
    stand = session.stand
    configured = getattr(stand, "vib_limit_ips", None)
    if configured:
        return float(configured)
    if stand.pump_family == "vertical_turbine":
        return DEFAULT_VIB_VS_IPS
    return DEFAULT_VIB_OH_BB_IPS


def _station_fracs(session: TestSession) -> list[float]:
    raw = getattr(session.stand, "mech_required_stations", None) or [1.0]
    return [float(x) for x in raw]


def assess_mechanical(session: TestSession) -> MechAssessment:
    stand = session.stand
    required_min = float(getattr(stand, "mech_required_minutes", None) or 10.0)
    required_fracs = _station_fracs(session)
    vlim = vib_limit_ips(session)
    tmax = float(getattr(stand, "bearing_temp_max_f", None) or 180.0)
    trise = float(getattr(stand, "bearing_temp_rise_f", None) or 70.0)

    present = {c for p in session.points for c in p.waveforms}
    missing = []
    if "flow" not in present:
        missing.append("FLOW")
    if "speed" not in present:
        missing.append("SPEED / RPM")
    vib_present = [k for k, _ in VIB_AXES if k in present]
    temp_present = [k for k, _ in TEMP_CHANS if k in present]
    if not vib_present:
        missing.append("vibration X/Y/Z")
    if "bearing_temp" not in present and "bearing_temp_de" not in present:
        missing.append("bearing temperature")

    purchase = []
    if not vib_present:
        purchase.append(
            "One triaxial IEPE accelerometer (or three uniaxial) on the bearing housing, "
            "channels X/Y/Z — NI-9234, ≥5 kHz, overall RMS velocity 10–1000 Hz"
        )
    if stand.pump_family == "vertical_turbine" and "vib_x" not in present:
        purchase.append("On VS units mount the triax at the HI 9.6.4 location (motor / discharge head)")
    if "bearing_temp" not in present:
        purchase.append("One bearing RTD (PT100). Optional second RTD on casing or bowl.")
    if "SPEED / RPM" in missing:
        purchase.append("Shaft tach or VFD speed feedback (needed to confirm rated-speed run)")

    # Elapsed time origin
    t0 = None
    times: list[float] = []
    for p in session.points:
        ts = _parse_time(
            p.raw_meta.get("PointStart")
            or p.raw_meta.get("point_start")
            or p.raw_meta.get("pointstart")
        )
        if ts is not None:
            if t0 is None:
                t0 = ts
            times.append((ts - t0).total_seconds())
        else:
            times.append(float(p.raw_meta.get("PointDuration") or 0.0) + (times[-1] if times else 0.0))

    sess = session.raw_meta.get("session") or {}
    duration = None
    if isinstance(sess, dict) and sess.get("Duration"):
        duration = float(sess["Duration"])
    if duration is None and times:
        duration = max(times) - min(times) if len(times) > 1 else sum(
            float(p.raw_meta.get("PointDuration") or 0) for p in session.points
        )
    duration_ok = bool(duration and duration >= required_min * 60.0)

    ambient_vals = [_wf_mean(p, "ambient_temp") for p in session.points]
    ambient_vals = [v for v in ambient_vals if v is not None]
    ambient_f = float(np.mean(ambient_vals)) if ambient_vals else None

    # Series for plots
    vib_series: list[MechSeries] = []
    for key, label in VIB_AXES:
        if key not in present:
            continue
        ys, ts, idxs = [], [], []
        for i, p in enumerate(session.points):
            val = _wf_rms(p, key)
            if val is None:
                continue
            ys.append(val)
            ts.append((times[i] if i < len(times) else float(i)) / 60.0)
            idxs.append(i)
        if ys:
            vib_series.append(MechSeries(ts, ys, label, "in/s rms", "vib", idxs))

    temp_series: list[MechSeries] = []
    for key, label in TEMP_CHANS:
        if key not in present:
            continue
        ys, ts, idxs = [], [], []
        for i, p in enumerate(session.points):
            val = _wf_mean(p, key)
            if val is None:
                continue
            ys.append(val)
            ts.append((times[i] if i < len(times) else float(i)) / 60.0)
            idxs.append(i)
        if ys:
            temp_series.append(MechSeries(ts, ys, label, "°F", "temp", idxs))

    # Cluster by flow fraction
    rated_q = stand.rated_flow or 0.0
    buckets: dict[float, list[int]] = {f: [] for f in required_fracs}
    other: list[int] = []
    for i, p in enumerate(session.points):
        q = from_si_flow(p.reduced.q_corr_m3s, stand.display_flow_unit) if p.reduced.q_corr_m3s else None
        if q is None or rated_q <= 0:
            other.append(i)
            continue
        frac = q / rated_q
        hit = None
        for f in required_fracs:
            if abs(frac - f) <= 0.06:
                hit = f
                break
        if hit is None:
            other.append(i)
        else:
            buckets[hit].append(i)

    def station_for(frac: float, indices: list[int], label: str) -> MechStation:
        if not indices:
            return MechStation(label, frac, None, 0.0, 0, None, None, None, None)
        qs, vibs, temps = [], [], []
        t_span = 0.0
        if len(indices) >= 2:
            t_span = abs(times[indices[-1]] - times[indices[0]])
        else:
            t_span = float(session.points[indices[0]].raw_meta.get("PointDuration") or 0.0)
        for i in indices:
            p = session.points[i]
            if p.reduced.q_corr_m3s is not None:
                qs.append(from_si_flow(p.reduced.q_corr_m3s, stand.display_flow_unit))
            for key, _ in VIB_AXES:
                val = _wf_rms(p, key)
                if val is not None:
                    vibs.append(val)
            for key, _ in TEMP_CHANS:
                if key == "ambient_temp":
                    continue
                val = _wf_mean(p, key)
                if val is not None:
                    temps.append(val)
        max_v = max(vibs) if vibs else None
        max_t = max(temps) if temps else None
        # AOR gets 1.3× POR if station is 80% or 120%
        lim = vlim * (AOR_FACTOR if abs(frac - 1.0) > 0.05 else 1.0)
        vpass = (max_v <= lim) if max_v is not None else None
        tpass = True if max_t is not None else None
        if max_t is not None and max_t > tmax:
            tpass = False
        if max_t is not None and ambient_f is not None and (max_t - ambient_f) > trise:
            tpass = False
        return MechStation(
            label=label,
            q_frac=frac,
            q_mean=float(np.mean(qs)) if qs else None,
            duration_s=t_span,
            n_points=len(indices),
            max_vib_ips=max_v,
            max_temp_f=max_t,
            vib_pass=vpass,
            temp_pass=tpass,
            point_ids=[session.points[i].point_id for i in indices],
            point_indices=indices,
        )

    stations = []
    labels = {0.8: "80% rated Q", 1.0: "100% rated Q", 1.2: "120% rated Q"}
    for f in required_fracs:
        stations.append(station_for(f, buckets.get(f, []), labels.get(f, f"{f:.0%} rated Q")))
    if other:
        stations.append(station_for(0.0, other, "Off-station / unspecified Q"))

    missing_stations = [s.label for s in stations if s.q_frac in required_fracs and s.n_points == 0]
    intent_bits = [
        f"Required stations: {', '.join(labels.get(f, str(f)) for f in required_fracs)}",
        f"Required hold: {required_min:.0f} min",
        f"Recorded: {duration/60:.1f} min" if duration else "Recorded duration unknown",
    ]
    if missing_stations:
        intent_bits.append("Missing stations: " + ", ".join(missing_stations))
    short = [s.label for s in stations if s.q_frac in required_fracs and s.duration_s < required_min * 60.0]
    if short:
        intent_bits.append("Short holds: " + ", ".join(short))
    intent_summary = "  ·  ".join(intent_bits)

    fails = []
    if not duration_ok:
        fails.append("duration")
    if missing_stations:
        fails.append("stations")
    if any(s.vib_pass is False for s in stations):
        fails.append("vibration")
    if any(s.temp_pass is False for s in stations):
        fails.append("bearing temperature")
    if missing:
        fails.append("sensors")
    if fails:
        summary = "Mechanical run not closed: " + ", ".join(fails) + "."
    else:
        summary = "Mechanical run meets configured HI duration, stations, vibration and temperature limits."

    return MechAssessment(
        duration_s=duration,
        duration_ok=duration_ok,
        required_minutes=required_min,
        required_stations=required_fracs,
        stations=stations,
        vib_limit_ips=vlim,
        temp_max_f=tmax,
        temp_rise_f=trise,
        ambient_f=ambient_f,
        vib_series=vib_series,
        temp_series=temp_series,
        missing_sensors=missing,
        purchase_list=purchase,
        intent_summary=intent_summary,
        summary=summary,
    )


def vibration_fft(y, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Single-sided amplitude spectrum, Hz vs in/s."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size < 8 or fs <= 0:
        return np.array([0.0]), np.array([0.0])
    y = y - float(np.mean(y))
    n = int(y.size)
    window = np.hanning(n)
    spec = np.fft.rfft(y * window)
    freq = np.fft.rfftfreq(n, 1.0 / fs)
    mag = (np.abs(spec) * 2.0) / max(window.sum(), 1.0)
    keep = freq <= 1000.0
    return freq[keep], mag[keep]
