"""NFPA 20 factory / acceptance points for centrifugal fire pumps.

Required test capacities and pressure limits (NFPA 20):
- Shutoff (churn): head ≤ 140% of rated head
- Rated capacity (100% Q): head ≥ 100% of rated head
- Overload (150% Q): head ≥ 65% of rated head
"""

from __future__ import annotations

from dataclasses import dataclass

from .curve import eval_fit, fit_session
from .models import TestSession
from .units import from_si_flow, from_si_length, to_si_flow, to_si_length


@dataclass
class NfpaCheck:
    name: str
    q_frac: float
    q_display: float
    h_limit_display: float
    h_actual_display: float | None
    passed: bool | None
    rule: str


def nfpa_points(session: TestSession, fits: dict | None = None) -> list[NfpaCheck]:
    """NFPA 20 checks use the same HI rated point."""
    stand = session.stand
    if not stand.rated_flow or not stand.rated_head:
        return []
    qg = to_si_flow(stand.rated_flow, stand.rated_flow_unit)
    hg = to_si_length(stand.rated_head, stand.rated_head_unit)
    fits = fits or fit_session(session)
    hfit = fits.get("H") if fits else None
    q_unit = stand.display_flow_unit
    h_unit = stand.display_head_unit

    specs = [
        ("Shutoff", 0.00, 1.40, "≤", "H(0) ≤ 140% rated"),
        ("Rated 100%", 1.00, 1.00, "≥", "H(Q_R) ≥ 100% rated"),
        ("Overload 150%", 1.50, 0.65, "≥", "H(1.5 Q_R) ≥ 65% rated"),
    ]
    out: list[NfpaCheck] = []
    for name, qf, hf, sense, rule in specs:
        q = qg * qf
        limit = hg * hf
        actual = eval_fit(hfit, q) if hfit is not None else None
        passed = None
        if actual is not None:
            passed = actual <= limit + 1e-9 if sense == "≤" else actual >= limit - 1e-9
        out.append(
            NfpaCheck(
                name=name,
                q_frac=qf,
                q_display=from_si_flow(q, q_unit),
                h_limit_display=from_si_length(limit, h_unit),
                h_actual_display=from_si_length(actual, h_unit) if actual is not None else None,
                passed=passed,
                rule=rule,
            )
        )
    return out
