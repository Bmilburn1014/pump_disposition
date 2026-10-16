"""Session-level review of ShopTech loss geometry and waveform QA.

Used after a TDMS load so the engineer can see inputs that will affect
hydraulic reduction or point validity before disposition.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .models import TestSession


@dataclass
class ReviewItem:
    severity: str  # "fail" | "warn" | "info"
    category: str  # "shoptech" | "waveform" | "channel"
    message: str


def _blank(v) -> bool:
    if v is None:
        return True
    s = str(v).strip()
    if s in ("", "None", "0", "0.0", "0.000"):
        return True
    try:
        return float(s) == 0.0
    except (TypeError, ValueError):
        return False


def review_shoptech(session: TestSession) -> list[ReviewItem]:
    st = (session.raw_meta or {}).get("shoptech") or {}
    if not isinstance(st, dict):
        st = {}
    items: list[ReviewItem] = []
    stand = session.stand

    # Rated / design values needed for HI grade and affinity
    if not stand.rated_flow:
        items.append(ReviewItem("warn", "shoptech", "No design/rated flow — HI grade and NFPA checks will be incomplete."))
    if not stand.rated_head:
        items.append(ReviewItem("warn", "shoptech", "No design/rated head — HI grade and NFPA checks will be incomplete."))
    if not stand.rated_speed_rpm:
        items.append(ReviewItem("warn", "shoptech", "No rated speed — affinity correction and performance-at-rpm will be incomplete."))

    # Loss path geometry
    for side, path in (("suction", stand.suction_path), ("discharge", stand.discharge_path)):
        if path is None or not path.elements:
            if side == "discharge" and stand.pump_family == "vertical_turbine":
                items.append(ReviewItem(
                    "warn", "shoptech",
                    "Vertical turbine discharge path has no column/adaptor elements — column losses will be zero.",
                ))
            continue
        for el in path.elements:
            label = el.label or el.kind
            has_geom = el.inside_diameter or el.downstream_diameter or el.length or el.k
            if not has_geom:
                continue
            if el.kind in {"pipe", "column"} and el.length and not el.inside_diameter:
                items.append(ReviewItem(
                    "fail", "shoptech",
                    f"{side} {label}: length present but no inside diameter — Darcy friction will be zero.",
                ))
            if el.kind in {"pipe", "column"} and el.inside_diameter and not el.length and not el.k:
                items.append(ReviewItem(
                    "warn", "shoptech",
                    f"{side} {label}: diameter present but no length or K — major loss will be zero.",
                ))
            if el.k == 1.0 and el.kind == "fitting_k":
                items.append(ReviewItem(
                    "info", "shoptech",
                    f"{side} {label}: K=1.0 looks like a ShopTech default — confirm it is intentional.",
                ))
            if el.inside_diameter and el.inside_diameter < 0.5:
                items.append(ReviewItem(
                    "warn", "shoptech",
                    f"{side} {label}: diameter {el.inside_diameter} {el.diameter_unit} is unusually small.",
                ))

    # Common ShopTech fields that affect losses but may be blank
    key_checks = [
        ("FT TOP COLUMN PIPE INSIDE DIA", "Column ID"),
        ("FT TOP COLUMN PIPE LENGTH TO TAP", "Column length to tap"),
        ("FLOW LINE INSIDE DIA", "Flow line ID"),
        ("NPSH TEST COLUMN PIPE INSIDE DIA", "NPSH column ID"),
    ]
    for key, name in key_checks:
        if key in st and _blank(st.get(key)) and stand.pump_family == "vertical_turbine":
            items.append(ReviewItem("info", "shoptech", f"{name} is blank or zero in ShopTech."))

    # Gauge type
    for ch in stand.channels:
        if ch.logical in {"suction_pressure", "discharge_pressure"} and ch.gauge_type == "unknown":
            items.append(ReviewItem(
                "warn", "shoptech",
                f"{ch.logical} gauge type is unknown — absolute vs gauge conversion may be wrong.",
            ))

    return items


def review_waveforms(session: TestSession) -> list[ReviewItem]:
    items: list[ReviewItem] = []
    if not session.points:
        items.append(ReviewItem("fail", "waveform", "No test points found in the file."))
        return items

    code_counts: Counter[str] = Counter()
    fail_points = 0
    warn_points = 0
    for p in session.points:
        worst = p.validity.worst if p.validity.flags else "ok"
        if worst == "fail":
            fail_points += 1
        elif worst == "warn":
            warn_points += 1
        for f in p.validity.flags:
            code_counts[f.code] += 1

    if fail_points:
        items.append(ReviewItem(
            "fail", "waveform",
            f"{fail_points} of {len(session.points)} points have fail-level waveform flags.",
        ))
    if warn_points:
        items.append(ReviewItem(
            "warn", "waveform",
            f"{warn_points} of {len(session.points)} points have warning-level waveform flags.",
        ))

    interesting = ["hi_fluctuation", "flatline", "nan", "spikes", "drift", "cavitation_hf", "instability", "daq_stability"]
    for code in interesting:
        n = code_counts.get(code, 0)
        if n:
            sev = "fail" if code in {"flatline", "nan", "hi_fluctuation"} else "warn"
            items.append(ReviewItem(sev, "waveform", f"{n} point(s) flagged for {code.replace('_', ' ')}."))

    # Missing expected channels
    present = {c for p in session.points for c in p.waveforms}
    expected = {"flow", "suction_pressure", "discharge_pressure"}
    missing = expected - present
    if missing and session.stand.test_type != "mechanical_run":
        items.append(ReviewItem(
            "fail", "channel",
            f"Missing expected channels: {', '.join(sorted(missing))}.",
        ))

    return items


def review_session(session: TestSession) -> list[ReviewItem]:
    return review_shoptech(session) + review_waveforms(session)


def format_review(items: list[ReviewItem]) -> str:
    if not items:
        return "No ShopTech or waveform issues detected."
    lines = []
    for it in items:
        lines.append(f"[{it.severity.upper()}]  {it.category}: {it.message}")
    return "\n".join(lines)
