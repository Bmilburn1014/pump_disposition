"""Normalize a messy DAQ dictionary into a TestSession."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .models import ChannelSpec, StandConfig, TestPoint, TestSession, Waveform

DEFAULT_CHANNELS = [
    ChannelSpec(logical="suction_pressure", aliases=["suction_p", "ps", "p_suct", "suction", "inlet_pressure", "p1"], unit="psi"),
    ChannelSpec(logical="discharge_pressure", aliases=["discharge_p", "pd", "p_disch", "discharge", "outlet_pressure", "p2"], unit="psi"),
    ChannelSpec(logical="flow", aliases=["q", "flowrate", "flow_rate", "gpm", "q_gpm"], unit="gpm"),
    ChannelSpec(logical="speed", aliases=["rpm", "n", "speed_rpm", "shaft_speed"], unit="rpm"),
    ChannelSpec(logical="power", aliases=["kw", "bhp", "shaft_power", "p_shaft", "watts"], unit="hp"),
    ChannelSpec(logical="torque", aliases=["tq", "shaft_torque"], unit="ft-lb"),
    ChannelSpec(logical="temperature", aliases=["temp", "t_water", "fluid_temp", "suction_temp"], unit="F"),
    ChannelSpec(logical="vib_x", aliases=["VIB_X", "X", "VIB_H", "VIB_DE_H"], unit="in/s"),
    ChannelSpec(logical="vib_y", aliases=["VIB_Y", "Y", "VIB_V", "VIB_DE_V"], unit="in/s"),
    ChannelSpec(logical="vib_z", aliases=["VIB_Z", "Z", "VIB_A", "VIB_DE_A"], unit="in/s"),
    ChannelSpec(logical="bearing_temp", aliases=["BRG_TEMP", "BEARING_TEMP", "BRG_TEMP_DE"], unit="F"),
    ChannelSpec(logical="casing_temp", aliases=["CASING_TEMP", "BOWL_TEMP"], unit="F"),
    ChannelSpec(logical="ambient_temp", aliases=["AMBIENT_TEMP"], unit="F"),
]

DEFAULT_META_ALIASES = {
    "serial": ["serial", "serial_number", "pump_serial", "sn"],
    "model": ["model", "pump_model", "size"],
    "impeller_dia": ["impeller_dia", "impeller_diameter", "dia", "d2"],
    "rated_speed": ["rated_speed", "rated_rpm", "nameplate_rpm"],
    "rated_flow": ["rated_flow", "rated_gpm", "qg"],
    "rated_head": ["rated_head", "rated_tdh", "hg"],
    "customer": ["customer", "sold_to", "end_user"],
    "so_number": ["so", "so_number", "sales_order", "job"],
    "test_date": ["test_date", "date", "datetime"],
    "tester": ["tester", "operator", "tech"],
}


_NUM_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:[.,]\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*"
    r"(?:psi|psig|psia|gpm|rpm|hp|bhp|kw|f|c|ft|in|%|bar)?\s*$",
    re.I,
)


def coerce_number(value: Any) -> float | None:
    """Best-effort parse of the human-entry junk that shows up in DAQ metadata."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.floating, np.integer)):
        if np.isnan(value):
            return None
        return float(value)
    text = str(value).strip()
    if text == "" or text.lower() in {"na", "n/a", "none", "null", "-", "--", "nan"}:
        return None
    text = text.replace(",", "")
    m = _NUM_RE.match(text)
    if m:
        return float(m.group(1))
    try:
        return float(text)
    except ValueError:
        return None


def _norm_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(key).strip().lower()).strip("_")


def load_stand(path: str | Path) -> StandConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if "channels" in data:
        data["channels"] = [ChannelSpec(**c) for c in data["channels"]]
    return StandConfig(**data)


def default_stand() -> StandConfig:
    return StandConfig(
        name="generic",
        channels=list(DEFAULT_CHANNELS),
        metadata_aliases=DEFAULT_META_ALIASES,
    )


def _as_array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, dict):
        for k in ("y", "data", "values", "samples", "waveform"):
            if k in value:
                return _as_array(value[k])
        return None
    if isinstance(value, (str, bytes)):
        return None
    try:
        arr = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if arr.size < 4:
        return None
    return arr


def _extract_time(blob: Any, n: int) -> np.ndarray | None:
    if not isinstance(blob, dict):
        return None
    for k in ("t", "time", "timestamp", "x"):
        if k in blob:
            try:
                t = np.asarray(blob[k], dtype=float).ravel()
            except (TypeError, ValueError):
                continue
            if t.size == n:
                return t
    fs = coerce_number(blob.get("fs") or blob.get("sample_rate") or blob.get("sample_rate_hz"))
    if fs and fs > 0:
        return np.arange(n, dtype=float) / fs
    return None


def _walk_named_arrays(obj: Any, prefix: str = "") -> dict[str, Any]:
    found: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            arr = _as_array(v)
            if arr is not None:
                found[_norm_key(key)] = v if isinstance(v, dict) else arr
            elif isinstance(v, dict):
                found.update(_walk_named_arrays(v, key))
            elif isinstance(v, list) and v and isinstance(v[0], dict):
                continue
    return found


def _pick_channel(named: dict[str, Any], spec: ChannelSpec) -> tuple[str | None, Any]:
    candidates = [_norm_key(spec.logical), *(_norm_key(a) for a in spec.aliases)]
    # exact first
    for cand in candidates:
        for key, val in named.items():
            tail = key.split(".")[-1]
            if tail == cand or key == cand:
                return key, val
    # substring
    for cand in candidates:
        for key, val in named.items():
            tail = key.split(".")[-1]
            if cand and cand in tail:
                return key, val
    return None, None


def _waveform_from(name: str, raw: Any, spec: ChannelSpec) -> Waveform | None:
    arr = _as_array(raw)
    if arr is None:
        return None
    t = _extract_time(raw, arr.size) if isinstance(raw, dict) else None
    unit = spec.unit
    fs = None
    if isinstance(raw, dict):
        unit = str(raw.get("unit") or raw.get("units") or spec.unit)
        fs = coerce_number(raw.get("fs") or raw.get("sample_rate") or raw.get("sample_rate_hz"))
        if t is None and fs:
            t = np.arange(arr.size, dtype=float) / fs
    if t is not None and t.size > 1 and fs is None:
        dt = float(np.median(np.diff(t)))
        if dt > 0:
            fs = 1.0 / dt
    return Waveform(name=name, y=arr, t=t, unit=unit, sample_rate_hz=fs)


def _point_list(data: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("points", "test_points", "datapoints", "runs", "samples"):
        if key in data and isinstance(data[key], list):
            return [p if isinstance(p, dict) else {"value": p} for p in data[key]]
    # one file = one point
    return [data]


def session_from_dict(data: dict[str, Any], stand: StandConfig | None = None, source: str = "") -> TestSession:
    stand = stand or default_stand()
    top_meta = {k: v for k, v in data.items() if not isinstance(v, (list, np.ndarray)) or k in {"points"}}
    unused: set[str] = set()
    points: list[TestPoint] = []

    raw_points = _point_list(data)
    used_keys: set[str] = set()

    for i, raw in enumerate(raw_points, start=1):
        named = _walk_named_arrays(raw)
        named.update(_walk_named_arrays({"root": raw}))
        wfs: dict[str, Waveform] = {}
        for spec in stand.channels or DEFAULT_CHANNELS:
            hit_key, blob = _pick_channel(named, spec)
            if hit_key is None:
                continue
            wf = _waveform_from(spec.logical, blob, spec)
            if wf is not None:
                wfs[spec.logical] = wf
                used_keys.add(hit_key)

        meta = {}
        for k, v in raw.items():
            if _as_array(v) is None and not (isinstance(v, dict) and _as_array(v) is not None):
                meta[_norm_key(k)] = v

        pid = (
            str(meta.get("point_id") or meta.get("name") or meta.get("id") or meta.get("tag") or f"TP{i:02d}")
        )
        points.append(TestPoint(point_id=pid, raw_meta=meta, waveforms=wfs))

    expected = {_norm_key(c.logical) for c in (stand.channels or DEFAULT_CHANNELS)}
    missing = sorted(expected - {c for p in points for c in p.waveforms})
    all_named = set()
    for raw in raw_points:
        all_named.update(_walk_named_arrays(raw).keys())
    unused = sorted(all_named - used_keys)

    return TestSession(
        source_path=source,
        raw_meta={_norm_key(k): v for k, v in top_meta.items() if k not in {"points", "test_points"}},
        unused_keys=unused,
        missing_keys=missing,
        stand=stand,
        points=points,
    )


def load_session(path: str | Path, stand: StandConfig | None = None) -> TestSession:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".pkl", ".pickle"}:
        with path.open("rb") as fh:
            data = pickle.load(fh)
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    elif suffix in {".yml", ".yaml"}:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    elif suffix == ".npz":
        npz = np.load(path, allow_pickle=True)
        data = {k: npz[k] for k in npz.files}
    elif suffix == ".tdms":
        from .tdms_io import session_from_tdms
        return session_from_tdms(path, stand=stand)
    else:
        raise ValueError(f"Unsupported session file type: {path.suffix}")
    if not isinstance(data, dict):
        raise TypeError("DAQ payload must be a dictionary")
    return session_from_dict(data, stand=stand, source=str(path))


def lookup_meta(meta: dict[str, Any], stand: StandConfig, logical: str) -> Any:
    aliases = [logical, *stand.metadata_aliases.get(logical, []), *DEFAULT_META_ALIASES.get(logical, [])]
    normalized = {_norm_key(k): v for k, v in meta.items()}
    for a in aliases:
        key = _norm_key(a)
        if key in normalized:
            return normalized[key]
    return None
