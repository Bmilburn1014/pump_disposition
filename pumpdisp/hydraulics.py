"""Reduce a valid (or override-accepted) point to Q, H, P, eta, NPSHA."""

from __future__ import annotations

import math

import numpy as np

from .losses import LossPath, path_from_legacy, path_loss_m
from .models import PipeLossSpec, ReducedPoint, StandConfig, TestPoint, TestSession
from .units import (
    G,
    from_si_flow,
    from_si_length,
    from_si_power,
    sg_to_density,
    to_rpm,
    to_si_flow,
    to_si_length,
    to_si_power,
    to_si_pressure,
    to_si_torque,
    to_kelvin,
    water_density_kg_m3,
)


def _mean_si(point: TestPoint, logical: str, converter, default_unit: str) -> float | None:
    wf = point.waveforms.get(logical)
    if wf is None:
        return None
    y = np.asarray(wf.y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return None
    unit = wf.unit or default_unit
    try:
        return float(np.mean([converter(v, unit) for v in (float(np.mean(y)),)]))
    except ValueError:
        # unit missing / mismatched — treat stored unit as already-converted if converter fails
        return float(np.mean(y))


def _pipe_area_m2(spec: PipeLossSpec) -> float:
    if spec.tap_area_override:
        # in2 or m2
        unit = (spec.tap_area_unit or "in2").lower()
        if unit in {"in2", "in^2", "sqin"}:
            return float(spec.tap_area_override) * 0.0254**2
        return float(spec.tap_area_override)
    d = to_si_length(spec.inside_diameter, spec.diameter_unit) if spec.inside_diameter else 0.0
    if d <= 0:
        return 0.0
    return math.pi * (d / 2.0) ** 2


def _velocity_m_s(q_m3s: float, area_m2: float) -> float:
    if area_m2 <= 0:
        return 0.0
    return q_m3s / area_m2


def _friction_loss_m(spec: PipeLossSpec, velocity_m_s: float) -> float:
    """Darcy plus minor K, expressed as metres of fluid."""
    if velocity_m_s == 0:
        return 0.0
    d = to_si_length(spec.inside_diameter, spec.diameter_unit) if spec.inside_diameter else 0.0
    L = to_si_length(spec.length, spec.length_unit) if spec.length else 0.0
    f = spec.darcy_f if spec.darcy_f else 0.0
    major = 0.0
    if d > 0 and L > 0 and f > 0:
        major = f * (L / d) * (velocity_m_s**2) / (2.0 * G)
    minor = spec.fitting_k * (velocity_m_s**2) / (2.0 * G)
    return major + minor


def _vapor_pa(stand: StandConfig, temp_c: float | None) -> float:
    if stand.vapor_pressure_psia is not None:
        return to_si_pressure(stand.vapor_pressure_psia, "psia")
    # Antoine for water if we have temperature; else 0.25 psi ~ 70 F default
    t = temp_c if temp_c is not None else 21.0
    # Tetens, kPa
    kpa = 0.61078 * math.exp((17.27 * t) / (t + 237.3))
    return kpa * 1000.0


def reduce_point(point: TestPoint, stand: StandConfig) -> TestPoint:
    ch_units = {c.logical: c.unit for c in stand.channels}

    q = _mean_si(point, "flow", to_si_flow, ch_units.get("flow", "gpm"))
    ps = _mean_si(point, "suction_pressure", to_si_pressure, ch_units.get("suction_pressure", "psi"))
    pd = _mean_si(point, "discharge_pressure", to_si_pressure, ch_units.get("discharge_pressure", "psi"))
    n = _mean_si(point, "speed", to_rpm, ch_units.get("speed", "rpm"))
    pwr = _mean_si(point, "power", to_si_power, ch_units.get("power", "hp"))
    tq = None
    if "torque" in point.waveforms:
        try:
            tq = _mean_si(point, "torque", to_si_torque, ch_units.get("torque", "ft-lb"))
        except ValueError:
            tq = float(np.nanmean(point.waveforms["torque"].y))

    temp_c = None
    if "temperature" in point.waveforms:
        wf = point.waveforms["temperature"]
        mean_t = float(np.nanmean(wf.y))
        unit = (wf.unit or ch_units.get("temperature") or "F").lower()
        if unit.startswith("c"):
            temp_c = mean_t
        elif unit.startswith("k"):
            temp_c = mean_t - 273.15
        else:
            temp_c = (mean_t - 32.0) * 5.0 / 9.0

    density = sg_to_density(stand.specific_gravity)
    if stand.specific_gravity == 1.0 and temp_c is not None:
        density = water_density_kg_m3(temp_c)

    # If power missing but torque + speed present
    if pwr is None and tq is not None and n is not None:
        omega = n * 2.0 * math.pi / 60.0
        pwr = tq * omega

    s_path = stand.suction_path
    d_path = stand.discharge_path
    if isinstance(s_path, dict):
        s_path = LossPath(**s_path)
    if isinstance(d_path, dict):
        d_path = LossPath(**d_path)
    if not isinstance(s_path, LossPath) or not getattr(s_path, "elements", None):
        s_path = path_from_legacy(
            stand.suction.inside_diameter, stand.suction.length, stand.suction.fitting_k,
            stand.suction.elevation, stand.suction.diameter_unit, stand.suction.length_unit,
            stand.suction.elevation_unit, stand.suction.darcy_f,
        )
    if not isinstance(d_path, LossPath) or not getattr(d_path, "elements", None):
        d_path = path_from_legacy(
            stand.discharge.inside_diameter, stand.discharge.length, stand.discharge.fitting_k,
            stand.discharge.elevation, stand.discharge.diameter_unit, stand.discharge.length_unit,
            stand.discharge.elevation_unit, stand.discharge.darcy_f,
        )

    s_loss = path_loss_m(s_path, q or 0.0, temp_c)
    d_loss = path_loss_m(d_path, q or 0.0, temp_c)
    zs = s_loss["elevation_m"]
    zd = d_loss["elevation_m"]
    area_s = s_loss["tap_area_m2"] or _pipe_area_m2(stand.suction)
    area_d = d_loss["tap_area_m2"] or _pipe_area_m2(stand.discharge)
    vs = _velocity_m_s(q or 0.0, area_s)
    vd = _velocity_m_s(q or 0.0, area_d)
    hv_s = vs**2 / (2.0 * G)
    hv_d = vd**2 / (2.0 * G)
    loss_s = s_loss["loss_m"]
    loss_d = d_loss["loss_m"]

    head_s = head_d = head = None
    if ps is not None:
        head_s = ps / (density * G) + zs + hv_s
    if pd is not None:
        head_d = pd / (density * G) + zd + hv_d
    if head_s is not None and head_d is not None:
        # HI 14.6: recover flange (or bowl) total head from tap readings.
        # Inlet loss is added to the pump; outlet loss is added on the discharge side.
        if stand.pump_family == "vertical_turbine" and stand.suction_kind == "open":
            head = head_d + loss_d + loss_s
        else:
            head = (head_d + loss_d) - (head_s - loss_s)

    cmap = stand.channel_map()
    suct_spec = cmap.get("suction_pressure")
    gauge = (suct_spec.gauge_type if suct_spec else "gauge") or "gauge"

    npsha = None
    if ps is not None:
        p_atm = to_si_pressure(stand.barometric_psia, "psia")
        p_abs_s = ps if gauge == "absolute" else ps + p_atm
        npsha = (p_abs_s / (density * G)) + zs + hv_s - (_vapor_pa(stand, temp_c) / (density * G))
        if stand.pump_family == "vertical_turbine":
            npsha = npsha - loss_s  # bring NPSHA to first-stage eye if suction path is column/can

    daq_tdh_m = None
    if "tdh_daq" in point.waveforms:
        try:
            daq_tdh_m = _mean_si(point, "tdh_daq", to_si_pressure, "psi")
            if daq_tdh_m is not None:
                daq_tdh_m = daq_tdh_m / (density * G)
        except Exception:
            daq_tdh_m = None
    valve_pct = None
    if "valve" in point.waveforms:
        valve_pct = float(np.nanmean(point.waveforms["valve"].y))
    fs_head = None
    if "first_stage_head" in point.waveforms:
        raw = float(np.nanmean(point.waveforms["first_stage_head"].y))
        unit = (point.waveforms["first_stage_head"].unit or "ft").lower()
        fs_head = raw * 0.3048 if unit in {"ft", "feet"} else raw

    hyd = None
    eta = None
    if q is not None and head is not None:
        hyd = density * G * q * head
        if pwr and pwr > 0:
            eta = hyd / pwr

    # Affinity to rated speed (volume flow ~ n, head ~ n^2, power ~ n^3)
    q_c = h_c = p_c = None
    n_rated = stand.rated_speed_rpm
    if n_rated and n and n > 1:
        ratio = n_rated / n
        q_c = q * ratio if q is not None else None
        h_c = head * ratio**2 if head is not None else None
        p_c = pwr * ratio**3 if pwr is not None else None
    else:
        q_c, h_c, p_c = q, head, pwr

    include = point.reduced.include_in_curve
    if point.validity.user_valid is False:
        include = False
    elif point.validity.user_valid is True:
        include = True
    elif not point.validity.auto_valid:
        include = False

    point.reduced = ReducedPoint(
        q_m3s=q,
        suction_pa=ps,
        discharge_pa=pd,
        n_rpm=n,
        power_w=pwr,
        torque_nm=tq,
        temp_c=temp_c,
        density_kg_m3=density,
        head_m=head,
        head_suction_m=head_s,
        head_discharge_m=head_d,
        velocity_head_s_m=hv_s,
        velocity_head_d_m=hv_d,
        loss_s_m=loss_s,
        loss_d_m=loss_d,
        npsha_m=npsha,
        hyd_power_w=hyd,
        eta_pump=eta,
        q_corr_m3s=q_c,
        h_corr_m=h_c,
        p_corr_w=p_c,
        first_stage_head_m=fs_head,
        daq_tdh_m=daq_tdh_m,
        valve_pct=valve_pct,
        loss_details=list(s_loss.get("details") or []) + list(d_loss.get("details") or []),
        include_in_curve=include,
    )
    return point


def reduce_session(session: TestSession) -> TestSession:
    session.points = [reduce_point(p, session.stand) for p in session.points]
    return session


def display_row(point: TestPoint, stand: StandConfig) -> dict[str, float | str | None]:
    r = point.reduced
    q_unit = stand.display_flow_unit
    h_unit = stand.display_head_unit
    p_unit = stand.display_power_unit
    return {
        "point": point.point_id,
        "valid": point.validity.is_valid,
        "include": r.include_in_curve,
        "Q": from_si_flow(r.q_corr_m3s, q_unit) if r.q_corr_m3s is not None else None,
        "H": from_si_length(r.h_corr_m, h_unit) if r.h_corr_m is not None else None,
        "P": from_si_power(r.p_corr_w, p_unit) if r.p_corr_w is not None else None,
        "eta_pct": 100.0 * r.eta_pump if r.eta_pump is not None else None,
        "N_rpm": r.n_rpm,
        "NPSHA": from_si_length(r.npsha_m, h_unit) if r.npsha_m is not None else None,
        "loss_s": from_si_length(r.loss_s_m, h_unit) if r.loss_s_m is not None else None,
        "loss_d": from_si_length(r.loss_d_m, h_unit) if r.loss_d_m is not None else None,
        "flags": ", ".join(f.code for f in point.validity.flags),
        "Q_unit": q_unit,
        "H_unit": h_unit,
        "P_unit": p_unit,
    }
