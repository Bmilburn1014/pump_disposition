"""Core data objects for a pump performance test session."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class ChannelSpec(BaseModel):
    """Maps a logical channel onto whatever name the DAQ used."""

    logical: str
    aliases: list[str] = Field(default_factory=list)
    unit: str = ""
    gauge_type: Literal["gauge", "absolute", "unknown"] = "unknown"
    expected_min: float | None = None
    expected_max: float | None = None


class PipeLossSpec(BaseModel):
    """Inlet or outlet tap-to-flange correction used in total-head reduction."""

    inside_diameter: float = 0.0
    diameter_unit: str = "in"
    length: float = 0.0
    length_unit: str = "ft"
    fitting_k: float = 0.0
    darcy_f: float = 0.019
    elevation: float = 0.0
    elevation_unit: str = "ft"
    tap_area_override: float | None = None
    tap_area_unit: str = "in2"


class StandConfig(BaseModel):
    name: str = "default"
    pump_family: Literal[
        "end_suction", "inline", "horizontal_split_case", "vertical_turbine", "unknown"
    ] = "unknown"
    suction_kind: Literal["closed", "open", "unknown"] = "unknown"
    test_type: Literal["performance", "npsh", "min_submergence", "mechanical_run"] = "performance"
    acceptance_grade: str = "2B"
    display_flow_unit: str = "gpm"
    display_head_unit: str = "ft"
    display_power_unit: str = "hp"
    display_pressure_unit: str = "psi"
    rated_speed_rpm: float | None = None
    rated_flow: float | None = None
    rated_head: float | None = None
    rated_power: float | None = None
    rated_efficiency_pct: float | None = None
    rated_flow_unit: str = "gpm"
    rated_head_unit: str = "ft"
    rated_power_unit: str = "hp"
    specific_gravity: float = 1.0
    barometric_psia: float = 14.696
    vapor_pressure_psia: float | None = None
    stages: int = 1
    npsh_drop_pct: float = 3.0
    first_stage_only_npsh: bool = True
    min_submergence_ft: float | None = None
    vib_limit_ips: float | None = None
    bearing_temp_max_f: float = 180.0
    bearing_temp_rise_f: float = 70.0
    mech_required_stations: list[float] = Field(default_factory=lambda: [1.0])
    mech_required_minutes: float = 10.0
    suction: PipeLossSpec = Field(default_factory=PipeLossSpec)
    discharge: PipeLossSpec = Field(default_factory=PipeLossSpec)
    suction_path: Any = None
    discharge_path: Any = None
    channels: list[ChannelSpec] = Field(default_factory=list)
    metadata_aliases: dict[str, list[str]] = Field(default_factory=dict)

    def channel_map(self) -> dict[str, ChannelSpec]:
        return {c.logical: c for c in self.channels}


class Waveform(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    y: np.ndarray
    t: np.ndarray | None = None
    unit: str = ""
    sample_rate_hz: float | None = None

    @property
    def n(self) -> int:
        return int(np.size(self.y))


class Flag(BaseModel):
    code: str
    severity: Literal["info", "warn", "fail"]
    message: str
    channel: str | None = None
    value: float | None = None
    limit: float | None = None


class Validity(BaseModel):
    auto_valid: bool = True
    user_valid: bool | None = None
    user_note: str = ""
    flags: list[Flag] = Field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return self.auto_valid if self.user_valid is None else self.user_valid

    @property
    def worst(self) -> str:
        order = {"info": 0, "warn": 1, "fail": 2}
        if not self.flags:
            return "ok"
        return max(self.flags, key=lambda f: order[f.severity]).severity


class ReducedPoint(BaseModel):
    """Time-average + hydraulically reduced values for one test point."""

    q_m3s: float | None = None
    suction_pa: float | None = None
    discharge_pa: float | None = None
    n_rpm: float | None = None
    power_w: float | None = None
    torque_nm: float | None = None
    temp_c: float | None = None
    density_kg_m3: float | None = None
    head_m: float | None = None
    head_suction_m: float | None = None
    head_discharge_m: float | None = None
    velocity_head_s_m: float | None = None
    velocity_head_d_m: float | None = None
    loss_s_m: float | None = None
    loss_d_m: float | None = None
    npsha_m: float | None = None
    hyd_power_w: float | None = None
    eta_pump: float | None = None
    q_corr_m3s: float | None = None
    h_corr_m: float | None = None
    p_corr_w: float | None = None
    first_stage_head_m: float | None = None
    daq_tdh_m: float | None = None
    valve_pct: float | None = None
    loss_details: list[dict] = Field(default_factory=list)
    include_in_curve: bool = True


class TestPoint(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    point_id: str
    raw_meta: dict[str, Any] = Field(default_factory=dict)
    waveforms: dict[str, Waveform] = Field(default_factory=dict)
    validity: Validity = Field(default_factory=Validity)
    reduced: ReducedPoint = Field(default_factory=ReducedPoint)
    waveform_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)


class TestSession(BaseModel):
    source_path: str = ""
    raw_meta: dict[str, Any] = Field(default_factory=dict)
    unused_keys: list[str] = Field(default_factory=list)
    missing_keys: list[str] = Field(default_factory=list)
    stand: StandConfig = Field(default_factory=StandConfig)
    points: list[TestPoint] = Field(default_factory=list)
    notes: str = ""
    fit_degree: int = 2
    nfpa20: bool = False
    display_rpm: float | None = None
    # Step 4 curves so the printed report matches what the engineer saw
    step4_fits: dict[str, Any] = Field(default_factory=dict)
    mech_intent_met: bool | None = None
    mech_intent_note: str = ""
