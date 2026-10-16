"""Darcy–Weisbach stand losses between the HI reference plane and the taps.

Hazen–Williams is not used. Geometry is per-pump: either filled from ShopTech
fields in the TDMS or from the stand YAML.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field

from .units import G, to_si_length

ElementKind = Literal[
    "pipe",
    "fitting_k",
    "sudden_expansion",
    "sudden_contraction",
    "reducer",
    "expander",
    "entrance",
    "exit",
    "column",
    "adaptor",
]


class LossElement(BaseModel):
    kind: ElementKind = "pipe"
    label: str = ""
    inside_diameter: float = 0.0
    downstream_diameter: float = 0.0
    diameter_unit: str = "in"
    length: float = 0.0
    length_unit: str = "ft"
    roughness_ft: float = 0.00015
    darcy_f: float | None = None
    k: float = 0.0
    included_angle_deg: float = 0.0
    velocity_ref: Literal["local", "smaller", "upstream", "downstream"] = "smaller"


class LossPath(BaseModel):
    elevation: float = 0.0
    elevation_unit: str = "ft"
    tap_diameter: float = 0.0
    tap_diameter_unit: str = "in"
    elements: list[LossElement] = Field(default_factory=list)

    def populated(self) -> bool:
        return any(
            e.length or e.k or e.downstream_diameter or e.inside_diameter
            for e in self.elements
        )


def shoptech_loss_candidates(st: dict) -> list[LossElement]:
    """Build optional loss elements from ShopTech header fields.

    Only fields with a usable diameter or a non-default K are returned.
    The engineer chooses which of these to apply; nothing is automatic.
    """
    def nz(key: str) -> float | None:
        raw = st.get(key)
        if raw is None or str(raw).strip() in {"", "0", "0.0", "0.000"}:
            return None
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return None
        return v if v != 0.0 else None

    out: list[LossElement] = []

    # Column friction (length + ID) or column K
    col_id = nz("FT TOP COLUMN PIPE INSIDE DIA") or nz("FT TOP COLUMN PIPE NOM PIPE SIZE")
    col_len = nz("FT TOP COLUMN PIPE LENGTH TO TAP") or nz("FT TOP COLUMN PIPE LENGTH AT TIME OF TEST")
    col_k = nz("FT TOP COLUMN PIPE LOSS COEFFICIENT")
    if col_id and col_len:
        out.append(LossElement(
            kind="column", label="ShopTech column to tap",
            inside_diameter=col_id, length=col_len,
        ))
    elif col_id and col_k:
        out.append(LossElement(
            kind="fitting_k", label="ShopTech column K",
            inside_diameter=col_id, k=col_k,
        ))

    # Discharge head K
    head_k = nz("FT DISCHARGE HEAD LOSS COEFFICIENT")
    head_d = nz("FT DISCHARGE HEAD NOM PIPE SIZE") or nz("FT DISCHARGE HEAD INLET DIA")
    if head_k:
        out.append(LossElement(
            kind="fitting_k", label="ShopTech discharge head",
            inside_diameter=head_d or col_id or 0.0, k=head_k,
        ))

    # Flow-line adaptors
    for i in range(1, 4):
        d1 = nz(f"FLOW LINE ADAPTOR INSIDE 1 DIA #{i}") or nz(f"FLOW LINE ADAPTOR NOM PIPE 1 SIZE #{i}")
        d2 = nz(f"FLOW LINE ADAPTOR INSIDE 2 DIA #{i}") or nz(f"FLOW LINE ADAPTOR NOM PIPE 2 SIZE #{i}")
        kk = nz(f"FLOW LINE ADAPTOR LOSS COEFFICIENT #{i}")
        if d1 or d2:
            out.append(LossElement(
                kind="adaptor", label=f"ShopTech flow-line adaptor {i}",
                inside_diameter=d1 or 0.0, downstream_diameter=d2 or 0.0,
                k=kk or 0.0,
            ))

    # Flow line tap-to-flange friction
    tap_len = nz("FLOW LINE DISTANCE FROM TAP TO FLANGE") or nz("FLOW LINE LENGTH")
    tap_d = nz("FLOW LINE INSIDE DIA") or nz("FLOW LINE STRAIGHT NOM PIPE SIZE #1")
    if tap_len and tap_d:
        out.append(LossElement(
            kind="pipe", label="ShopTech flow line to flange",
            inside_diameter=tap_d, length=tap_len,
        ))

    # NPSH column
    npsh_id = nz("NPSH TEST COLUMN PIPE INSIDE DIA") or nz("NPSH TEST COLUMN PIPE NOM PIPE SIZE")
    npsh_len = nz("NPSH TEST COLUMN PIPE LENGTH TO TAP")
    if npsh_id and npsh_len:
        out.append(LossElement(
            kind="column", label="ShopTech NPSH column to tap",
            inside_diameter=npsh_id, length=npsh_len,
        ))

    return out


def area_m2(diameter: float, unit: str) -> float:
    d = to_si_length(diameter, unit) if diameter else 0.0
    return math.pi * (d / 2.0) ** 2 if d > 0 else 0.0


def swamee_jain_f(re: float, rel_rough: float) -> float:
    if re <= 0:
        return 0.02
    if re < 2320:
        return 64.0 / max(re, 1.0)
    rr = max(rel_rough, 1e-12)
    return 0.25 / (math.log10(rr / 3.7 + 5.74 / (re**0.9))) ** 2


def water_nu_m2s(temp_c: float | None) -> float:
    t = 20.0 if temp_c is None else float(temp_c)
    return 1.79e-6 / (1.0 + 0.0337 * t + 0.00022 * t * t)


def _k_sudden_expansion(d_small: float, d_large: float) -> float:
    if d_large <= 0 or d_small <= 0:
        return 0.0
    return (1.0 - (d_small / d_large) ** 2) ** 2


def _k_sudden_contraction(d_small: float, d_large: float) -> float:
    if d_large <= 0 or d_small <= 0:
        return 0.0
    beta2 = min(1.0, (d_small / d_large) ** 2)
    return 0.5 * (1.0 - beta2)


def _k_gradual(kind: str, d_small: float, d_large: float, angle_deg: float) -> float:
    sudden = (
        _k_sudden_expansion(d_small, d_large)
        if kind == "expander"
        else _k_sudden_contraction(d_small, d_large)
    )
    if angle_deg <= 0:
        return sudden
    a = abs(angle_deg)
    if kind == "expander":
        factor = 0.15 if a <= 8 else 0.30 if a <= 15 else 0.55 if a <= 30 else 0.80 if a <= 45 else 1.0
        return sudden * factor
    if a <= 30:
        return max(0.02, sudden * 0.15)
    if a <= 45:
        return max(0.04, sudden * 0.25)
    if a <= 60:
        return max(0.07, sudden * 0.40)
    return sudden


def element_loss_m(elem: LossElement, q_m3s: float, temp_c: float | None = None) -> dict:
    d_up = to_si_length(elem.inside_diameter, elem.diameter_unit) if elem.inside_diameter else 0.0
    d_dn = (
        to_si_length(elem.downstream_diameter, elem.diameter_unit)
        if elem.downstream_diameter
        else d_up
    )
    positives = [x for x in (d_up, d_dn) if x > 0]
    d_small = min(positives) if positives else 0.0
    d_large = max(d_up, d_dn)

    def vel(d_m: float) -> float:
        if d_m <= 0:
            return 0.0
        return q_m3s / (math.pi * (d_m / 2.0) ** 2)

    v_up, v_dn, v_small = vel(d_up), vel(d_dn), vel(d_small)
    ref = elem.velocity_ref
    if ref == "upstream":
        v_ref, d_ref = v_up, d_up
    elif ref == "downstream":
        v_ref, d_ref = v_dn, d_dn
    elif ref == "local":
        v_ref, d_ref = v_up, d_up
    else:
        v_ref, d_ref = v_small, d_small

    k = 0.0
    major = 0.0
    kind = elem.kind

    if kind in {"pipe", "column"} and d_up > 0 and elem.length:
        L = to_si_length(elem.length, elem.length_unit)
        nu = water_nu_m2s(temp_c)
        re = v_up * d_up / nu if nu > 0 else 0.0
        e = elem.roughness_ft * 0.3048
        f = elem.darcy_f if elem.darcy_f else swamee_jain_f(re, e / d_up if d_up else 0.0)
        major = f * (L / d_up) * (v_up**2) / (2.0 * G)
        k = f * (L / d_up)
        v_ref, d_ref = v_up, d_up
    elif kind == "sudden_expansion":
        k = _k_sudden_expansion(d_small, d_large)
    elif kind == "sudden_contraction":
        k = _k_sudden_contraction(d_small, d_large)
    elif kind == "expander":
        k = _k_gradual("expander", d_small, d_large, elem.included_angle_deg)
    elif kind == "reducer":
        k = _k_gradual("reducer", d_small, d_large, elem.included_angle_deg)
    else:
        k = elem.k
        if d_small > 0 and d_large > d_small + 1e-9 and k == 0:
            # adaptor with two diameters but blank K — treat as sudden
            k = _k_sudden_expansion(d_small, d_large) if d_dn > d_up else _k_sudden_contraction(d_small, d_large)

    minor = k * (v_ref**2) / (2.0 * G) if kind not in {"pipe", "column"} else 0.0
    return {
        "label": elem.label or kind,
        "kind": kind,
        "k": k,
        "v_ref_m_s": v_ref,
        "d_ref_m": d_ref,
        "loss_m": major + minor,
        "major_m": major,
        "minor_m": minor,
    }


def path_loss_m(path: LossPath | None, q_m3s: float, temp_c: float | None = None) -> dict:
    if path is None or not path.elements:
        return {
            "loss_m": 0.0,
            "details": [],
            "elevation_m": 0.0,
            "tap_area_m2": 0.0,
        }
    details = [element_loss_m(e, q_m3s, temp_c) for e in path.elements]
    return {
        "loss_m": sum(d["loss_m"] for d in details),
        "details": details,
        "elevation_m": to_si_length(path.elevation, path.elevation_unit) if path.elevation else 0.0,
        "tap_area_m2": area_m2(path.tap_diameter, path.tap_diameter_unit),
    }


def path_from_legacy(inside_diameter: float, length: float, fitting_k: float,
                     elevation: float, diameter_unit="in", length_unit="ft",
                     elevation_unit="ft", darcy_f: float | None = 0.019) -> LossPath:
    elems = []
    if inside_diameter and length:
        elems.append(LossElement(
            kind="pipe", label="tap spool",
            inside_diameter=inside_diameter, diameter_unit=diameter_unit,
            length=length, length_unit=length_unit, darcy_f=darcy_f,
        ))
    if fitting_k:
        elems.append(LossElement(
            kind="fitting_k", label="lumped K",
            inside_diameter=inside_diameter, diameter_unit=diameter_unit, k=fitting_k,
        ))
    return LossPath(
        elevation=elevation, elevation_unit=elevation_unit,
        tap_diameter=inside_diameter, tap_diameter_unit=diameter_unit,
        elements=elems,
    )
