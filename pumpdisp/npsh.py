"""NPSH3 from a suction-throttle sweep (HI 14.6 Type I / Type II).

Multistage units use first-stage head when that channel exists; otherwise
total head / stages is used and flagged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import TestSession
from .units import from_si_length, from_si_flow


@dataclass
class Npsh3Result:
    flow_label: str
    q_display: float
    h0_display: float
    npsh3_display: float | None
    drop_pct: float
    used_first_stage: bool
    n_points: int
    notes: str
    q_m3s: float = 0.0
    h0_m: float = 0.0
    npsh3_m: float | None = None
    samples: list = None  # (npsha_m, head_m, point)


def cluster_npsh(session: TestSession, drop_pct: float | None = None, q_tol_pct: float = 4.0) -> list[Npsh3Result]:
    """Group a suction-throttle sweep by flow and find the 3% head drop."""
    drop = drop_pct if drop_pct is not None else session.stand.npsh_drop_pct
    rows = []
    for p in session.points:
        if p.reduced.q_corr_m3s is None or p.reduced.npsha_m is None:
            continue
        h, first = _head_for_npsh(session, p)
        if h is None:
            continue
        rows.append((p.reduced.q_corr_m3s, p.reduced.npsha_m, h, first, p, p.reduced.include_in_curve))
    if not rows:
        return []

    qs = np.array([r[0] for r in rows])
    order = np.argsort(qs)
    clusters: list[list] = []
    for idx in order:
        q, *_ = rows[idx]
        if not clusters or abs(q - np.mean([c[0] for c in clusters[-1]])) / max(q, 1e-12) > q_tol_pct / 100.0:
            clusters.append([rows[idx]])
        else:
            clusters[-1].append(rows[idx])

    results: list[Npsh3Result] = []
    h_unit = session.stand.display_head_unit
    q_unit = session.stand.display_flow_unit
    for cluster in clusters:
        cluster = sorted(cluster, key=lambda r: r[1], reverse=True)
        work = [c for c in cluster if c[5]] or cluster
        h_vals = [c[2] for c in work]
        n_ref = max(1, len(work) // 3)
        h0 = float(np.mean(h_vals[:n_ref]))
        target = h0 * (1.0 - drop / 100.0)
        npsh3 = None
        notes = ""
        for a, b in zip(work, work[1:]):
            ha, hb = a[2], b[2]
            if ha >= target >= hb or ha <= target <= hb:
                if hb != ha:
                    t = (target - ha) / (hb - ha)
                    npsh3 = a[1] + t * (b[1] - a[1])
                else:
                    npsh3 = b[1]
                break
        if npsh3 is None:
            if min(h_vals) > target:
                notes = "3% drop not reached — more suction throttle needed"
            else:
                notes = "Head already down at the highest NPSHA point"
        used_first = any(c[3] for c in cluster)
        if session.stand.stages > 1 and not used_first:
            notes = (notes + "; " if notes else "") + (
                f"first-stage head not logged — used total H/{session.stand.stages}"
            )
        q_mean = float(np.mean([c[0] for c in cluster]))
        results.append(
            Npsh3Result(
                flow_label=f"{from_si_flow(q_mean, q_unit):.1f} {q_unit}",
                q_display=from_si_flow(q_mean, q_unit),
                h0_display=from_si_length(h0, h_unit),
                npsh3_display=from_si_length(npsh3, h_unit) if npsh3 is not None else None,
                drop_pct=drop,
                used_first_stage=used_first,
                n_points=len(cluster),
                notes=notes,
                q_m3s=q_mean,
                h0_m=h0,
                npsh3_m=npsh3,
                samples=[(c[1], c[2], c[4]) for c in cluster],
            )
        )
    return results


def _head_for_npsh(session: TestSession, point) -> tuple[float | None, bool]:
    """Return head in metres used for the 3% drop, and whether it is first-stage."""
    stand = session.stand
    if "first_stage_head" in point.waveforms:
        y = np.asarray(point.waveforms["first_stage_head"].y, dtype=float)
        y = y[np.isfinite(y)]
        if y.size:
            unit = point.waveforms["first_stage_head"].unit or stand.display_head_unit
            # already a head, convert to m if needed
            mean = float(np.mean(y))
            if unit.lower() in {"ft", "feet"}:
                return mean * 0.3048, True
            return mean, True
    h = point.reduced.head_m
    if h is None:
        return None, False
    if stand.stages and stand.stages > 1:
        return h / stand.stages, False
    return h, False


def npsh3_by_flow(session: TestSession, drop_pct: float | None = None, q_tol_pct: float = 4.0) -> list[Npsh3Result]:
    return cluster_npsh(session, drop_pct=drop_pct, q_tol_pct=q_tol_pct)
