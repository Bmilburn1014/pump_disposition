"""Unit conversion helpers. Internal hydraulics use SI (Pa, m3/s, m, kg/m3, rad/s, W)."""

from __future__ import annotations

G = 9.80665  # m/s^2
WATER_4C_KG_M3 = 1000.0

_PRESSURE_TO_PA = {
    "pa": 1.0,
    "kpa": 1e3,
    "mpa": 1e6,
    "bar": 1e5,
    "mbar": 100.0,
    "psi": 6894.757293168,
    "psig": 6894.757293168,
    "psia": 6894.757293168,
    "psf": 47.88025898,
    "inwc": 248.84,
    "inh2o": 248.84,
    "ftwc": 2988.98,
    "fth2o": 2988.98,
    "inhg": 3386.389,
    "mmhg": 133.322,
    "torr": 133.322,
}

_FLOW_TO_M3S = {
    "m3/s": 1.0,
    "m3s": 1.0,
    "l/s": 1e-3,
    "lps": 1e-3,
    "l/min": 1e-3 / 60.0,
    "lpm": 1e-3 / 60.0,
    "m3/h": 1.0 / 3600.0,
    "m3h": 1.0 / 3600.0,
    "gpm": 6.30901964e-5,
    "usgpm": 6.30901964e-5,
    "gph": 6.30901964e-5 / 60.0,
    "cfs": 0.028316846592,
    "ft3/s": 0.028316846592,
}

_LENGTH_TO_M = {
    "m": 1.0,
    "mm": 0.001,
    "cm": 0.01,
    "in": 0.0254,
    "inch": 0.0254,
    "ft": 0.3048,
    "feet": 0.3048,
}

_SPEED_TO_RPM = {
    "rpm": 1.0,
    "r/min": 1.0,
    "hz": 60.0,
    "rps": 60.0,
    "rad/s": 60.0 / (2.0 * 3.141592653589793),
}

_POWER_TO_W = {
    "w": 1.0,
    "kw": 1000.0,
    "hp": 745.6998715822702,
    "bhp": 745.6998715822702,
    "mhp": 735.49875,
}

_TORQUE_TO_NM = {
    "n-m": 1.0,
    "nm": 1.0,
    "n.m": 1.0,
    "in-lbf": 0.112984829333,
    "in-lb": 0.112984829333,
    "ft-lbf": 1.35581794833,
    "ft-lb": 1.35581794833,
}

_TEMP_K_OFFSET = {
    "c": lambda t: t + 273.15,
    "degc": lambda t: t + 273.15,
    "celsius": lambda t: t + 273.15,
    "f": lambda t: (t - 32.0) * 5.0 / 9.0 + 273.15,
    "degf": lambda t: (t - 32.0) * 5.0 / 9.0 + 273.15,
    "k": lambda t: t,
    "kelvin": lambda t: t,
}


def _norm(unit: str | None) -> str:
    if not unit:
        return ""
    return (
        str(unit)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("³", "3")
        .replace("°", "")
    )


def to_si_pressure(value: float, unit: str | None) -> float:
    key = _norm(unit) or "pa"
    if key not in _PRESSURE_TO_PA:
        raise ValueError(f"Unknown pressure unit: {unit}")
    return float(value) * _PRESSURE_TO_PA[key]


def to_si_flow(value: float, unit: str | None) -> float:
    key = _norm(unit) or "m3/s"
    if key not in _FLOW_TO_M3S:
        raise ValueError(f"Unknown flow unit: {unit}")
    return float(value) * _FLOW_TO_M3S[key]


def to_si_length(value: float, unit: str | None) -> float:
    key = _norm(unit) or "m"
    if key not in _LENGTH_TO_M:
        raise ValueError(f"Unknown length unit: {unit}")
    return float(value) * _LENGTH_TO_M[key]


def to_rpm(value: float, unit: str | None) -> float:
    key = _norm(unit) or "rpm"
    if key not in _SPEED_TO_RPM:
        raise ValueError(f"Unknown speed unit: {unit}")
    return float(value) * _SPEED_TO_RPM[key]


def to_si_power(value: float, unit: str | None) -> float:
    key = _norm(unit) or "w"
    if key not in _POWER_TO_W:
        raise ValueError(f"Unknown power unit: {unit}")
    return float(value) * _POWER_TO_W[key]


def to_si_torque(value: float, unit: str | None) -> float:
    key = _norm(unit) or "nm"
    if key not in _TORQUE_TO_NM:
        raise ValueError(f"Unknown torque unit: {unit}")
    return float(value) * _TORQUE_TO_NM[key]


def to_kelvin(value: float, unit: str | None) -> float:
    key = _norm(unit) or "c"
    if key not in _TEMP_K_OFFSET:
        raise ValueError(f"Unknown temperature unit: {unit}")
    return float(_TEMP_K_OFFSET[key](float(value)))


def from_si_pressure(pa: float, unit: str) -> float:
    return float(pa) / _PRESSURE_TO_PA[_norm(unit)]


def from_si_flow(m3s: float, unit: str) -> float:
    return float(m3s) / _FLOW_TO_M3S[_norm(unit)]


def from_si_length(m: float, unit: str) -> float:
    return float(m) / _LENGTH_TO_M[_norm(unit)]


def from_si_power(w: float, unit: str) -> float:
    return float(w) / _POWER_TO_W[_norm(unit)]


def sg_to_density(sg: float, ref: float = WATER_4C_KG_M3) -> float:
    return float(sg) * ref


def water_density_kg_m3(temp_c: float) -> float:
    """Simple IAPWS-ish polynomial good enough for shop water ~0-40 C."""
    t = float(temp_c)
    return (
        999.83952
        + 16.945176 * t
        - 7.9870401e-3 * t**2
        - 46.170461e-6 * t**3
        + 105.56302e-9 * t**4
        - 280.54253e-12 * t**5
    ) / (1.0 + 16.879850e-3 * t)
