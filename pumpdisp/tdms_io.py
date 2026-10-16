"""Read the factory LabVIEW TDMS schema used on the test stand."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from nptdms import TdmsFile

from .ingest import DEFAULT_CHANNELS, DEFAULT_META_ALIASES, coerce_number, default_stand
from .losses import LossElement, LossPath
from .models import ChannelSpec, StandConfig, TestPoint, TestSession, Waveform

_NUM_ZERO = {"", "0", "0.0", "0.000", "0.0000"}


def _clean_unit(raw: Any, fallback: str = "") -> str:
    if raw is None:
        return fallback
    text = str(raw).strip().strip("'\"")
    return text or fallback


def _num(value: Any) -> float | None:
    n = coerce_number(value)
    if n is None:
        return None
    return n


def _nonzero(value: Any) -> float | None:
    n = _num(value)
    if n is None or n == 0:
        return None
    return n


def shoptech_map(tdms: TdmsFile) -> dict[str, str]:
    if "ShopTech" not in [g.name for g in tdms.groups()]:
        return {}
    g = tdms["ShopTech"]
    params = list(g["Parameter"][:]) if "Parameter" in g else []
    vals = list(g["Value"][:]) if "Value" in g else []
    out: dict[str, str] = {}
    for p, v in zip(params, vals):
        key = str(p).strip()
        if key and key not in out:
            out[key] = "" if v is None else str(v).strip()
    return out


def _guess_family(st: dict[str, str]) -> str:
    col = _nonzero(st.get("FT TOP COLUMN PIPE INSIDE DIA") or st.get("JOB COLUMN PIPE INSIDE DIA"))
    bowl = (st.get("BOWL SIZE AND MODEL 1") or "").strip()
    if col or (bowl and bowl not in _NUM_ZERO):
        return "vertical_turbine"
    model = (st.get("MODEL") or st.get("Pump Model") or "").upper()
    if "INLINE" in model or "IL" == model[:2]:
        return "inline"
    if "BB" in model or "SPLIT" in model:
        return "horizontal_split_case"
    return "end_suction"


def _guess_test_type(tdms: TdmsFile, st: dict[str, str]) -> str:
    shop = tdms["ShopTech"].properties if "ShopTech" in [g.name for g in tdms.groups()] else {}
    raw = str(shop.get("TestType") or st.get("TEST TYPE") or "performance").lower()
    if "npsh" in raw:
        return "npsh"
    if "submer" in raw:
        return "min_submergence"
    if "mech" in raw:
        return "mechanical_run"
    return "performance"


def stand_from_shoptech(st: dict[str, str], existing: StandConfig | None = None) -> StandConfig:
    stand = existing or default_stand()
    stand.name = st.get("Pump Model") or st.get("MODEL") or stand.name
    stand.pump_family = _guess_family(st)
    stand.test_type = stand.test_type or "performance"
    stand.specific_gravity = _num(st.get("DESIGN SG")) or stand.specific_gravity
    stand.rated_speed_rpm = _nonzero(st.get("PLOT RPM") or st.get("DESIGN RPM 1")) or stand.rated_speed_rpm
    stand.rated_flow = _nonzero(st.get("DESIGN FLOW 1")) or stand.rated_flow
    stand.rated_head = _nonzero(st.get("DESIGN BOWL TDH 1") or st.get("DESIGN PUMP TDH 1")) or stand.rated_head
    stand.rated_power = _nonzero(st.get("DESIGN BOWL HP 1") or st.get("DESIGN PUMP HP 1") or st.get("JOB DRIVER FULL LOAD HP")) or stand.rated_power
    stand.rated_efficiency_pct = _nonzero(st.get("DESIGN BOWL EFF 1") or st.get("DESIGN PUMP EFF 1")) or stand.rated_efficiency_pct
    stand.stages = int(_num(st.get("TOTAL NUMBER OF STAGES")) or 1)
    stand.min_submergence_ft = _nonzero(st.get("MINIMUM DESIGN SUBMERGENCE"))
    units_q = (st.get("PLOTTING FLOW RATE UNITS") or "GPM").lower()
    units_h = (st.get("PLOTTING PRESSURE UNITS") or "FT").lower()
    units_p = (st.get("PLOTTING POWER UNITS") or "HP").lower()
    stand.display_flow_unit = "gpm" if "gpm" in units_q else stand.display_flow_unit
    stand.display_head_unit = "ft" if units_h in {"ft", "feet"} else stand.display_head_unit
    stand.display_power_unit = "hp" if units_p == "hp" else stand.display_power_unit
    stand.rated_flow_unit = stand.display_flow_unit
    stand.rated_head_unit = stand.display_head_unit
    stand.rated_power_unit = stand.display_power_unit

    # Build discharge path from ShopTech column / adaptor / head fields when present.
    d_elems: list[LossElement] = []
    col_id = _nonzero(st.get("FT TOP COLUMN PIPE INSIDE DIA") or st.get("FT TOP COLUMN PIPE NOM PIPE SIZE"))
    col_len = _nonzero(st.get("FT TOP COLUMN PIPE LENGTH TO TAP") or st.get("FT TOP COLUMN PIPE LENGTH AT TIME OF TEST"))
    col_k = _num(st.get("FT TOP COLUMN PIPE LOSS COEFFICIENT"))
    if col_id and col_len:
        d_elems.append(LossElement(
            kind="column", label="top column to tap",
            inside_diameter=col_id, length=col_len,
        ))
    elif col_id and col_k and col_k not in {0.0, 1.0}:
        d_elems.append(LossElement(
            kind="fitting_k", label="column K",
            inside_diameter=col_id, k=col_k,
        ))
    head_k = _nonzero(st.get("FT DISCHARGE HEAD LOSS COEFFICIENT"))
    head_d = _nonzero(st.get("FT DISCHARGE HEAD NOM PIPE SIZE"))
    if head_k:
        d_elems.append(LossElement(
            kind="fitting_k", label="discharge head",
            inside_diameter=head_d or col_id or 0.0, k=head_k,
        ))
    for i in range(1, 4):
        d1 = _nonzero(st.get(f"FLOW LINE ADAPTOR NOM PIPE 1 SIZE #{i}"))
        d2 = _nonzero(st.get(f"FLOW LINE ADAPTOR NOM PIPE 2 SIZE #{i}"))
        kk = _num(st.get(f"FLOW LINE ADAPTOR LOSS COEFFICIENT #{i}"))
        if d1 or d2:
            d_elems.append(LossElement(
                kind="adaptor", label=f"flow-line adaptor {i}",
                inside_diameter=d1 or 0.0, downstream_diameter=d2 or 0.0,
                k=kk or 0.0,
            ))
    tap_len = _nonzero(st.get("FLOW LINE DISTANCE FROM TAP TO FLANGE"))
    tap_d = _nonzero(st.get("FLOW LINE STRAIGHT NOM PIPE SIZE #1"))
    if tap_len and tap_d:
        d_elems.append(LossElement(
            kind="pipe", label="flow line tap to flange",
            inside_diameter=tap_d, length=tap_len,
        ))
    if d_elems:
        stand.discharge_path = LossPath(
            tap_diameter=tap_d or col_id or 0.0,
            elements=d_elems,
        )

    npsh_len = _nonzero(st.get("NPSH TEST COLUMN PIPE LENGTH TO TAP"))
    npsh_id = _nonzero(st.get("NPSH TEST COLUMN PIPE INSIDE DIA") or st.get("NPSH TEST COLUMN PIPE NOM PIPE SIZE"))
    if npsh_id and npsh_len:
        stand.suction_path = LossPath(
            tap_diameter=npsh_id,
            elements=[LossElement(kind="column", label="NPSH column to tap",
                                  inside_diameter=npsh_id, length=npsh_len)],
        )

    # Channel aliases matching this DAQ
    extra = [
        ChannelSpec(logical="suction_pressure", aliases=["SUCTION_PRESSURE", "Suction_Pressure"], unit="psi", gauge_type="gauge"),
        ChannelSpec(logical="discharge_pressure", aliases=["DISCHARGE_PRESSURE", "Discharge_Pressure"], unit="psi", gauge_type="gauge"),
        ChannelSpec(logical="flow", aliases=["FLOW", "3IN_FLOW_METER", "flow"], unit="gpm"),
        ChannelSpec(logical="power", aliases=["POWER", "kw"], unit="kw"),
        ChannelSpec(logical="tdh_daq", aliases=["TDH"], unit="psi"),
        ChannelSpec(logical="valve", aliases=["VALVE_FEEDBACK", "Valve_Feedback"], unit="%"),
        ChannelSpec(logical="first_stage_head", aliases=["FIRST_STAGE_HEAD", "H1", "STAGE1_TDH"], unit="ft"),
        ChannelSpec(logical="speed", aliases=["SPEED", "RPM", "SHAFT_SPEED"], unit="rpm"),
        ChannelSpec(logical="vibration", aliases=["VIBRATION"], unit="in/s"),
        ChannelSpec(logical="vib_x", aliases=["VIB_X", "X", "VIB_H", "VIB_DE_H"], unit="in/s"),
        ChannelSpec(logical="vib_y", aliases=["VIB_Y", "Y", "VIB_V", "VIB_DE_V"], unit="in/s"),
        ChannelSpec(logical="vib_z", aliases=["VIB_Z", "Z", "VIB_A", "VIB_DE_A"], unit="in/s"),
        ChannelSpec(logical="bearing_temp", aliases=["BRG_TEMP", "BEARING_TEMP", "BRG_TEMP_DE"], unit="F"),
        ChannelSpec(logical="casing_temp", aliases=["CASING_TEMP", "BOWL_TEMP", "BRG_TEMP_NDE"], unit="F"),
        ChannelSpec(logical="ambient_temp", aliases=["AMBIENT_TEMP", "AMBIENT"], unit="F"),
        ChannelSpec(logical="liquid_level", aliases=["LEVEL", "SUMP_LEVEL", "SUBMERGENCE"], unit="ft"),
    ]
    have = {c.logical for c in stand.channels}
    for c in extra:
        if c.logical not in have:
            stand.channels.append(c)
        else:
            existing = next(x for x in stand.channels if x.logical == c.logical)
            for a in c.aliases:
                if a not in existing.aliases:
                    existing.aliases.append(a)
    return stand


def _waveform_from_channel(logical: str, ch, spec: ChannelSpec | None) -> Waveform:
    y = np.asarray(ch[:], dtype=float)
    unit = _clean_unit(ch.properties.get("unit_string") or ch.properties.get("Unit"), spec.unit if spec else "")
    fs = coerce_number(ch.properties.get("SampleRate")) or 100.0
    t = np.arange(y.size, dtype=float) / fs if fs else None
    return Waveform(name=logical, y=y, t=t, unit=unit, sample_rate_hz=fs)


def _match_logical(ch_name: str, stand: StandConfig) -> str | None:
    n = ch_name.strip()
    if n.endswith("_Raw"):
        return None  # prefer filtered
    for spec in stand.channels or DEFAULT_CHANNELS:
        aliases = [spec.logical, *spec.aliases]
        if n == spec.logical or n in aliases:
            return spec.logical
        if n.lower() == spec.logical.lower() or n.lower() in {a.lower() for a in aliases}:
            return spec.logical
    # raw fallback if filtered missing
    return None


def session_from_tdms(path: str | Path, stand: StandConfig | None = None) -> TestSession:
    path = Path(path)
    tdms = TdmsFile.read(str(path))
    st = shoptech_map(tdms)
    stand = stand_from_shoptech(st, existing=stand)
    stand.test_type = _guess_test_type(tdms, st)

    sess_props = dict(tdms["Session"].properties) if "Session" in [g.name for g in tdms.groups()] else {}
    cfg_props = dict(tdms["Configuration"].properties) if "Configuration" in [g.name for g in tdms.groups()] else {}

    points: list[TestPoint] = []
    point_groups = [g for g in tdms.groups() if g.name.startswith("TestPoints/")]
    point_groups.sort(key=lambda g: g.name)
    for i, g in enumerate(point_groups, start=1):
        wfs: dict[str, Waveform] = {}
        used = set()
        for ch in g.channels():
            logical = _match_logical(ch.name, stand)
            if logical is None:
                continue
            if logical in wfs:
                continue
            spec = next((c for c in stand.channels if c.logical == logical), None)
            wfs[logical] = _waveform_from_channel(logical, ch, spec)
            used.add(ch.name)
        pid = g.name.split("/")[-1]
        meta = {k: v for k, v in g.properties.items()}
        meta["group"] = g.name
        points.append(TestPoint(point_id=pid, raw_meta=meta, waveforms=wfs))

    present = {c for p in points for c in p.waveforms}
    expected = {
        "suction_pressure", "discharge_pressure", "flow", "power",
    }
    missing = sorted(expected - present)
    standard = (st.get("TEST STANDARD") or "").upper()
    nfpa = any(tok in standard for tok in ("NFPA", "UL", "FM", "FIRE"))

    raw_meta: dict[str, Any] = {
        "session": sess_props,
        "configuration": cfg_props,
        "shoptech": st,
        "customer": st.get("CUSTOMER NAME"),
        "model": st.get("MODEL") or st.get("Pump Model"),
        "order_number": st.get("ORDER NUMBER"),
        "shop_tech": (tdms["ShopTech"].properties.get("ShopTechNumber")
                      if "ShopTech" in [g.name for g in tdms.groups()] else None),
        "test_type": stand.test_type,
        "test_standard": st.get("TEST STANDARD"),
        "start_time": sess_props.get("StartTime"),
    }
    return TestSession(
        source_path=str(path),
        raw_meta=raw_meta,
        unused_keys=[],
        missing_keys=missing,
        stand=stand,
        points=points,
        notes=st.get("PLOTTING NOTES") or "",
        nfpa20=nfpa,
    )
