"""One-call analysis: ingest → waveform QA → hydraulic reduction."""

from __future__ import annotations

from pathlib import Path

from .curve import check_guarantee, fit_session
from .export_xlsx import export_workbook
from .hydraulics import reduce_session
from .ingest import load_session, load_stand, session_from_dict
from .models import StandConfig, TestSession
from .waveform import assess_session


def analyze(session: TestSession) -> TestSession:
    assess_session(session)
    reduce_session(session)
    return session


def analyze_file(path: str | Path, stand: StandConfig | str | Path | None = None) -> TestSession:
    if isinstance(stand, (str, Path)):
        stand = load_stand(stand)
    session = load_session(path, stand=stand)
    return analyze(session)


def analyze_dict(data: dict, stand: StandConfig | None = None) -> TestSession:
    session = session_from_dict(data, stand=stand)
    return analyze(session)


def export_analyzed(session: TestSession, path: str | Path) -> Path:
    fits = fit_session(session)
    guarantee = check_guarantee(session, fits)
    return export_workbook(session, path, guarantee=guarantee)
