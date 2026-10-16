"""Fit cleaned H-Q / P-Q / eta-Q curves and check the guarantee point."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.polynomial import polyfit, polyval

from .hi_tables import ACCEPTANCE_TOLERANCE
from .models import StandConfig, TestSession
from .units import from_si_flow, from_si_length, from_si_power, to_si_flow, to_si_length, to_si_power


@dataclass
class CurveFit:
    kind: str
    degree: int
    coeffs: np.ndarray  # lowest order first
    q: np.ndarray
    y: np.ndarray
    q_grid: np.ndarray
    y_grid: np.ndarray
    rms: float


@dataclass
class GuaranteeResult:
    grade: str
    qg: float | None
    hg: float | None
    pg: float | None
    eta_g: float | None
    h_at_qg: float | None
    p_at_qg: float | None
    eta_at_qg: float | None
    q_pass: bool | None
    h_pass: bool | None
    p_pass: bool | None
    eta_pass: bool | None
    notes: str


def _included_xy(session: TestSession, y_attr: str) -> tuple[np.ndarray, np.ndarray]:
    qs, ys = [], []
    for p in session.points:
        if not p.reduced.include_in_curve:
            continue
        q = p.reduced.q_corr_m3s
        y = getattr(p.reduced, y_attr)
        if q is None or y is None:
            continue
        qs.append(q)
        ys.append(y)
    if not qs:
        return np.array([]), np.array([])
    order = np.argsort(qs)
    return np.asarray(qs)[order], np.asarray(ys)[order]


def fit_poly(q: np.ndarray, y: np.ndarray, degree: int = 2) -> CurveFit | None:
    if q.size < max(3, degree + 1):
        degree = max(1, min(degree, q.size - 1))
    if q.size < 2:
        return None
    coeffs = polyfit(q, y, degree)
    yhat = polyval(q, coeffs)
    rms = float(np.sqrt(np.mean((y - yhat) ** 2)))
    q_grid = np.linspace(q.min(), q.max() * 1.05 if q.max() else 1.0, 80)
    return CurveFit(
        kind="poly",
        degree=degree,
        coeffs=coeffs,
        q=q,
        y=y,
        q_grid=q_grid,
        y_grid=polyval(q_grid, coeffs),
        rms=rms,
    )


def fit_session(session: TestSession, degree: int | None = None) -> dict[str, CurveFit | None]:
    degree = int(session.fit_degree if degree is None else degree)
    degree = max(1, min(degree, 4))
    hq = _included_xy(session, "h_corr_m")
    pq = _included_xy(session, "p_corr_w")
    eq = _included_xy(session, "eta_pump")
    return {
        "H": fit_poly(*hq, degree=degree) if hq[0].size else None,
        "P": fit_poly(*pq, degree=degree) if pq[0].size else None,
        "eta": fit_poly(*eq, degree=degree) if eq[0].size else None,
    }


def fit_label(fit: CurveFit | None, y_name: str = "y") -> str:
    if fit is None or fit.coeffs is None or len(fit.coeffs) == 0:
        return f"{y_name}: no fit"
    terms = []
    for i, c in enumerate(fit.coeffs):
        if abs(c) < 1e-18:
            continue
        if i == 0:
            terms.append(f"{c:.4g}")
        elif i == 1:
            terms.append(f"{c:+.4g} Q")
        else:
            terms.append(f"{c:+.4g} Q^{i}")
    body = " ".join(terms) if terms else "0"
    return f"{y_name} = {body}   (deg {fit.degree}, RMS {fit.rms:.4g})"


def eval_fit(fit: CurveFit | None, q: float) -> float | None:
    if fit is None:
        return None
    return float(polyval(q, fit.coeffs))


def check_guarantee(session: TestSession, fits: dict[str, CurveFit | None] | None = None) -> GuaranteeResult:
    stand = session.stand
    grade = (stand.acceptance_grade or "2B").upper()
    tol = ACCEPTANCE_TOLERANCE.get(grade, ACCEPTANCE_TOLERANCE["2B"])
    fits = fits or fit_session(session)

    qg = to_si_flow(stand.rated_flow, stand.rated_flow_unit) if stand.rated_flow else None
    hg = to_si_length(stand.rated_head, stand.rated_head_unit) if stand.rated_head else None
    pg = to_si_power(stand.rated_power, stand.rated_power_unit) if stand.rated_power else None
    etag = (stand.rated_efficiency_pct / 100.0) if stand.rated_efficiency_pct else None

    h_at = eval_fit(fits.get("H"), qg) if qg is not None else None
    p_at = eval_fit(fits.get("P"), qg) if qg is not None else None
    e_at = eval_fit(fits.get("eta"), qg) if qg is not None else None

    def band(actual: float | None, guaranteed: float | None, window: tuple[float | None, float | None], higher_is_better: bool) -> bool | None:
        if actual is None or guaranteed is None:
            return None
        lo_pct, hi_pct = window
        lo = guaranteed * (1.0 + (lo_pct or 0.0) / 100.0) if lo_pct is not None else None
        hi = guaranteed * (1.0 + (hi_pct or 0.0) / 100.0) if hi_pct is not None else None
        if lo is not None and actual < lo:
            return False
        if hi is not None and actual > hi:
            return False
        return True

    # HI/ISO H-Q guarantee: fitted curve must intersect the tolerance cross.
    # Practical shop check used here: at QG, H is inside tH, and at HG the
    # interpolated Q would be inside tQ. We evaluate H(QG) against tH and also
    # invert the polynomial for Q(HG) when possible.
    h_pass = band(h_at, hg, tol["H"], True) if h_at is not None and hg is not None else None
    q_pass = None
    if fits.get("H") is not None and qg is not None and hg is not None:
        # Approximate Q at guaranteed head by sampling the grid.
        grid_q, grid_h = fits["H"].q_grid, fits["H"].y_grid
        if grid_h.min() <= hg <= grid_h.max() or True:
            # nearest
            q_at_h = float(grid_q[np.argmin(np.abs(grid_h - hg))])
            q_pass = band(q_at_h, qg, tol["Q"], True)
    p_pass = None
    if p_at is not None and pg is not None:
        # Power optional: typically upper bound only
        p_pass = band(p_at, pg, tol["P"], False)
    eta_pass = None
    if e_at is not None and etag is not None:
        eta_pass = band(e_at, etag, tol["eta"], True)

    notes = f"Grade {grade} evaluated at rated flow on the fitted curve."
    return GuaranteeResult(
        grade=grade,
        qg=qg,
        hg=hg,
        pg=pg,
        eta_g=etag,
        h_at_qg=h_at,
        p_at_qg=p_at,
        eta_at_qg=e_at,
        q_pass=q_pass,
        h_pass=h_pass,
        p_pass=p_pass,
        eta_pass=eta_pass,
        notes=notes,
    )
