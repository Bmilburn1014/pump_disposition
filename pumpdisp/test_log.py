"""Append a stamped test disposition to a local log.

One JSON object per line so the file can be opened later without a database.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .models import TestSession

DEFAULT_LOG = Path(__file__).resolve().parents[2] / "test_log.jsonl"


def append_stamp(
    session: TestSession,
    stamp: str,
    note: str = "",
    pdf_path: str | None = None,
    log_path: str | Path | None = None,
    program_result: str = "",
    program_details: str = "",
    program_overridden: bool = False,
) -> Path:
    path = Path(log_path) if log_path else DEFAULT_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = session.raw_meta or {}
    st = meta.get("shoptech") or {}
    row = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "stamp": stamp,
        "note": note,
        "program_result": program_result,
        "program_details": program_details,
        "program_overridden": bool(program_overridden),
        "source": session.source_path,
        "shop_tech": meta.get("shop_tech") or st.get("ORDER NUMBER"),
        "customer": meta.get("customer") or st.get("CUSTOMER NAME"),
        "model": meta.get("model") or st.get("MODEL") or session.stand.name,
        "test_type": session.stand.test_type,
        "grade": session.stand.acceptance_grade,
        "nfpa20": bool(session.nfpa20),
        "fit_degree": session.fit_degree,
        "points": len(session.points),
        "included": sum(1 for p in session.points if p.reduced.include_in_curve),
        "pdf": pdf_path or "",
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return path
