"""Shop-form PDF matching the existing customer test report.

Page 1 — curve sheet (NPSH3 vs Q, or H vs Q for performance).
Page 2 — datasheets: test info / pump / equipment + raw readings and
reduced performance at rated speed.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from .curve import check_guarantee, fit_session
from .mechanical import assess_mechanical
from .models import TestSession
from .npsh import cluster_npsh
from .units import from_si_flow, from_si_length, from_si_power, to_si_length

NAVY = (0.09, 0.20, 0.31)
RED = (0.82, 0.14, 0.10)

ALIASES = {
    "customer": ["CUSTOMER NAME", "CUSTOMER"],
    "project": ["PROJECT NAME 1", "PROJECT NAME", "PROJECT"],
    "remarks": ["PLOTTING NOTES", "REMARKS", "NOTES"],
    "pump": ["Pump Model", "MODEL", "BOWL SIZE AND MODEL 1"],
    "stages": ["TOTAL NUMBER OF STAGES", "NUMBER OF STAGES", "STAGES"],
    "serial": ["SERIAL NUMBER", "PUMP SERIAL", "SERIAL", "EQUIPMENT NUMBER", "ORDER NUMBER"],
    "test_no": ["ORDER NUMBER", "TEST NUMBER", "TEST #", "TEST NO"],
    "operator": ["OPERATOR", "TESTED BY", "TECH", "TEST TECH"],
    "imp1": ["IMPELLER PART NUMBER 1", "IMPELLER PART NUMBER", "IMP 1"],
    "imp2": ["IMPELLER PART NUMBER 2", "IMP 2"],
    "imp3": ["IMPELLER PART NUMBER 3", "IMP 3"],
    "dia1": ["UPPER IMPELLER DIA 1", "IMPELLER TRIM", "IMPELLER DIAMETER", "IMP DIA"],
    "dia2": ["UPPER IMPELLER DIA 2", "IMP 2 DIA"],
    "dia3": ["UPPER IMPELLER DIA 3", "IMP 3 DIA"],
    "lateral": ["BEST LATERAL #1", "LATERAL SETTING", "LATERAL"],
    "top_bowl": ["TOP BOWL PART NUMBER", "TOP BOWL PN", "TOP BOWL"],
    "std_bowl": ["INTERMEDIATE BOWL PART NUMBER 1", "STD BOWL PN"],
    "bowl_shaft": ["SHAFT DIAMETER ", "SHAFT DIAMETER", "BOWL SHAFT DIA", "JOB COLUMN SHAFT DIA"],
    "bowl_len": ["BOWL LENGTH"],
    "imp_finish": ["IMP FINISH", "IMPELLER FINISH"],
    "file1": ["IMP 1 FILING", "IMP 1 FILE"],
    "flow_meter": ["FLOW METER", "FLOW METER TYPE", "FLOW METER SIZE"],
    "pd_gauge": ["LINE PRESSURE SENSOR", "DISCHARGE GAUGE"],
    "ps_gauge": ["NPSH PRESSURE SENSOR", "SUCTION GAUGE"],
    "speed_sensor": ["RPM SENSOR", "SPEED SENSOR", "TACH"],
    "column": ["FT TOP COLUMN PIPE INSIDE DIA", "NPSH TEST COLUMN PIPE INSIDE DIA", "COLUMN ID"],
    "column_len": ["FT TOP COLUMN PIPE LENGTH TO TAP", "FT TOP COLUMN PIPE LENGTH AT TIME OF TEST"],
    "lineshaft": ["ELS/OLS", "FT TOP ELS TUBE OUTSIDE DIA", "JOB ELS TUBE OUTSIDE DIA", "LINE SHAFT"],
    "suct_pipe": ["NPSH TEST COLUMN PIPE INSIDE DIA", "SUCTION PIPE ID/L"],
    "disch_pipe": ["FLOW LINE INSIDE DIA", "FT TOP COLUMN PIPE INSIDE DIA", "FLOW LINE"],
    "flow_line": ["FLOW LINE", "FLOW LINE INSIDE DIA"],
    "dyno": ["DYNO LOAD CELL SENSOR", "DYNAMOMETER", "LOAD CELL"],
    "kw_meter": ["KILOWATT METER SENSOR", "KW METER", "POWER METER"],
    "lab_motor_hp": ["FT ELECTRIC DRIVER POWER", "JOB DRIVER FULL LOAD HP"],
    "lab_motor_rpm": ["FT ELECTRIC DRIVER SPEED", "JOB ELECTRICAL DRIVER FULL LOAD RPM"],
    "test_standard": ["TEST STANDARD"],
    "application": ["APPLICATION"],
    "water_temp": ["DESIGN TEMP", "WATER TEMPERATURE SENSOR"],
}


def _shop(session: TestSession) -> dict:
    st = (session.raw_meta or {}).get("shoptech") or {}
    return st if isinstance(st, dict) else {}


def _blank(v) -> bool:
    if v is None:
        return True
    s = str(v).strip()
    if s in ("", "None", "Select...", "Select Type…"):
        return True
    try:
        return float(s) == 0.0
    except (TypeError, ValueError):
        return False


def _nice(v) -> str:
    if _blank(v):
        return ""
    s = str(v).strip()
    try:
        f = float(s)
        if abs(f - int(f)) < 1e-9:
            return str(int(f))
        return f"{f:.3f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return s


def _pick(st: dict, names: list[str], default: str = "") -> str:
    for n in names:
        v = st.get(n)
        if not _blank(v):
            return _nice(v)
    return default


def _g(session: TestSession) -> dict[str, str]:
    st = _shop(session)
    meta = session.raw_meta or {}
    stand = session.stand
    sess = meta.get("session") or {}
    out = {k: _pick(st, v) for k, v in ALIASES.items()}
    out["customer"] = out["customer"] or str(meta.get("customer") or "")
    out["pump"] = out["pump"] or str(meta.get("model") or stand.name)
    bits = [out.get("application"), out.get("test_standard"), out.get("project"), session.notes]
    if not out["remarks"]:
        out["remarks"] = " · ".join(b for b in bits if b and not _blank(b))
    out["test_type"] = (stand.test_type or "performance").replace("_", " ").title()
    out["grade"] = stand.acceptance_grade
    out["sg"] = _nice(stand.specific_gravity)
    out["rated_q"] = _nice(stand.rated_flow)
    out["rated_h"] = _nice(stand.rated_head)
    out["rated_n"] = _nice(getattr(session, "display_rpm", None) or stand.rated_speed_rpm)
    out["stages"] = out["stages"] or _nice(stand.stages)
    start = sess.get("StartTime") or meta.get("start_time") or ""
    out["date"] = str(start)[:10] if start else datetime.now().strftime("%Y-%m-%d")
    out["atm"] = f"{stand.barometric_psia * 2.03602:.2f}"
    out["test_no"] = out["test_no"] or _nice(meta.get("shop_tech") or meta.get("order_number"))
    hp, rpm = out.get("lab_motor_hp"), out.get("lab_motor_rpm")
    out["lab_motor"] = " / ".join(x for x in (f"{hp} HP" if hp else "", f"{rpm} RPM" if rpm else "") if x)
    if out.get("column") and out.get("column_len"):
        out["column"] = f"{out['column']} ID / {out['column_len']}"
    elif out.get("column"):
        out["column"] = f"{out['column']} ID"
    out["serial"] = _pick(st, ["SERIAL NUMBER", "EQUIPMENT NUMBER", "SERIAL"])
    out["impeller_trim"] = _pick(st, ["IMPELLER TRIM", "TRIM"])
    out["impeller_pn"] = _pick(st, ["IMPELLER PART NUMBER", "IMPELLER PN"])
    return out


def _fmt(v, nd=1):
    if v is None:
        return ""
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def _psi(pa):
    return None if pa is None else pa / 6894.757293168


def _ftlb(nm):
    return None if nm is None else nm / 1.35581794833


def _head_psi(head_m, sg=1.0):
    if head_m is None:
        return None
    return (head_m / 0.3048) * sg / 2.3067


def _rect(c, x, y, w, h):
    c.setStrokeColorRGB(*NAVY)
    c.setLineWidth(1.0)
    c.rect(x, y, w, h, stroke=1, fill=0)


def _line(c, x1, y1, x2, y2, w=0.8):
    c.setStrokeColorRGB(*NAVY)
    c.setLineWidth(w)
    c.line(x1, y1, x2, y2)


def _text(c, x, y, s, size=8, bold=False, color=NAVY):
    c.setFillColorRGB(*color)
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    c.drawString(x, y, str(s or ""))


def _center(c, x, y, s, size=8, bold=False, color=NAVY):
    c.setFillColorRGB(*color)
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    c.drawCentredString(x, y, str(s or ""))


def _fit(c, x, y, s, max_w, size=8, bold=False):
    font = "Helvetica-Bold" if bold else "Helvetica"
    c.setFillColorRGB(*NAVY)
    c.setFont(font, size)
    text = "" if s in (None, "") else str(s)
    if c.stringWidth(text, font, size) <= max_w:
        c.drawString(x, y, text)
        return
    while text and c.stringWidth(text + "…", font, size) > max_w:
        text = text[:-1]
    c.drawString(x, y, text + "…")


def _kv(c, x, y, label, value, lw=78, max_w=110):
    _text(c, x, y, label, size=8)
    _fit(c, x + lw, y, "" if value in (None, "") else str(value), max_w, size=8)


def _status_text(session: TestSession) -> str:
    if session.stand.test_type == "npsh":
        clusters = cluster_npsh(session)
        if clusters and all(cl.npsh3_display is not None for cl in clusters):
            return "PASS"
        return "REVIEW"
    if session.stand.test_type == "mechanical_run":
        m = assess_mechanical(session)
        if "not closed" in m.summary.lower():
            return "REVIEW"
        return "PASS"
    g = check_guarantee(session)
    known = [v for v in (g.h_pass, g.q_pass, g.p_pass, g.eta_pass) if v is not None]
    if not known:
        return "REVIEW"
    return "PASS" if all(known) else "FAIL"


def _axis_rms(point, key: str):
    wf = point.waveforms.get(key)
    if wf is None:
        return None
    y = np.asarray(wf.y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return None
    y = y - float(np.mean(y))
    return float(np.sqrt(np.mean(y * y)))


def _temp_mean(point, key: str):
    wf = point.waveforms.get(key)
    if wf is None:
        return None
    y = np.asarray(wf.y, dtype=float)
    y = y[np.isfinite(y)]
    return float(np.mean(y)) if y.size else None


def _chart_png(session: TestSession, dest: Path) -> Path:
    stand = session.stand
    fig, ax = plt.subplots(figsize=(9.6, 3.15), dpi=140)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.grid(True, which="both", color="#D0D5DA", lw=0.6)
    ax.minorticks_on()
    ax.tick_params(labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#16324F")
    if stand.test_type == "npsh":
        xs, ys = [], []
        for cl in cluster_npsh(session):
            if cl.npsh3_display is None:
                continue
            xs.append(cl.q_display)
            ys.append(cl.npsh3_display)
        if xs:
            order = np.argsort(xs)
            ax.plot([xs[i] for i in order], [ys[i] for i in order], color="#1F6F73", lw=1.6)
            ax.scatter(xs, ys, s=36, c="#1F6F73", zorder=3)
        ax.set_xlabel("Flow (GPM)", fontsize=9)
        ax.set_ylabel("NPSH3 (FT)", fontsize=9)
    else:
        q_unit, h_unit = stand.display_flow_unit, stand.display_head_unit
        fits = fit_session(session)
        qi, hi, qe, he = [], [], [], []
        for p in session.points:
            if p.reduced.q_corr_m3s is None or p.reduced.h_corr_m is None:
                continue
            q = from_si_flow(p.reduced.q_corr_m3s, q_unit)
            h = from_si_length(p.reduced.h_corr_m, h_unit)
            if p.reduced.include_in_curve:
                qi.append(q); hi.append(h)
            else:
                qe.append(q); he.append(h)
        ax.scatter(qi, hi, s=28, c="#16324F", zorder=3)
        if qe:
            ax.scatter(qe, he, s=28, c="#B42318", marker="x", zorder=3)
        if fits.get("H") is not None:
            qg = [from_si_flow(float(v), q_unit) for v in fits["H"].q_grid]
            hg = [from_si_length(float(v), h_unit) for v in fits["H"].y_grid]
            ax.plot(qg, hg, color="#16324F", lw=1.7)
        if stand.rated_flow and stand.rated_head:
            ax.scatter([stand.rated_flow], [stand.rated_head], s=50, marker="s", c="#C47B16", zorder=4)
        ax.set_xlabel(f"Flow ({q_unit.upper()})", fontsize=9)
        ax.set_ylabel(f"Head ({h_unit.upper()})", fontsize=9)
    fig.tight_layout(pad=0.3)
    fig.savefig(dest, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return dest


def _perf_charts_png(session: TestSession, dest: Path) -> Path:
    """Three stacked certified-test plots at the Step 4 display speed."""
    stand = session.stand
    sg = stand.specific_gravity or 1.0
    target = getattr(session, "display_rpm", None)
    stored = getattr(session, "step4_fits", None) or {}
    fits = fit_session(session)
    fig, axes = plt.subplots(3, 1, figsize=(7.7, 7.15), dpi=150, sharex=True)
    fig.patch.set_facecolor("white")
    specs = [
        ("h_corr_m", "Head (PSI)", "#16324F", "H",
         lambda m: _head_psi(m, sg) if m is not None else None,
         _head_psi(to_si_length(stand.rated_head, stand.rated_head_unit), sg) if stand.rated_head else None),
        ("p_corr_w", "Power (HP)", "#1F6F73", "P",
         lambda w: from_si_power(w, "hp") if w is not None else None,
         stand.rated_power),
        ("eta_pump", "Efficiency (%)", "#5B3A6E", "eta",
         lambda e: 100.0 * e if e is not None else None,
         stand.rated_efficiency_pct),
    ]
    for ax, (attr, ylab, color, fitkey, conv, rated) in zip(axes, specs):
        ax.set_facecolor("white")
        ax.grid(True, which="both", color="#D0D5DA", lw=0.55)
        ax.minorticks_on()
        ax.tick_params(labelsize=7)
        for sp in ax.spines.values():
            sp.set_color("#16324F")
        # Collect everything that must stay on the axes
        xs, ys = [], []
        # Prefer the Step 4 curve so the print matches the screen
        stored_fit = stored.get(fitkey)
        if stored_fit:
            qg = [from_si_flow(float(v), "gpm") for v in stored_fit["q"]]
            if fitkey == "H":
                yg = [_head_psi(float(v), sg) for v in stored_fit["y"]]
            elif fitkey == "P":
                yg = [from_si_power(float(v), "hp") for v in stored_fit["y"]]
            else:
                yg = [float(v) * 100.0 for v in stored_fit["y"]]
            ax.plot(qg, yg, color=color, lw=1.6)
            xs.extend(qg); ys.extend(yg)
        else:
            fit = fits.get("H" if fitkey == "H" else ("P" if fitkey == "P" else "eta"))
            if fit is not None:
                qg = [from_si_flow(float(v), "gpm") for v in fit.q_grid]
                if fitkey == "H":
                    yg = [_head_psi(float(v), sg) for v in fit.y_grid]
                elif fitkey == "P":
                    yg = [from_si_power(float(v), "hp") for v in fit.y_grid]
                else:
                    yg = [float(v) * 100.0 for v in fit.y_grid]
                ax.plot(qg, yg, color=color, lw=1.6)
                xs.extend(qg); ys.extend(yg)
        # HI rated point as a dashed tolerance cross (same as Step 4)
        if stand.rated_flow and rated and fitkey == "H":
            from .hi_tables import ACCEPTANCE_TOLERANCE
            grade = (stand.acceptance_grade or "2B").upper()
            tol = ACCEPTANCE_TOLERANCE.get(grade, ACCEPTANCE_TOLERANCE["2B"])
            tq, th = tol["Q"], tol["H"]
            qg_r = stand.rated_flow
            q_lo = qg_r * (1.0 + (tq[0] or 0.0) / 100.0)
            q_hi = qg_r * (1.0 + (tq[1] or 0.0) / 100.0)
            h_lo = rated * (1.0 + (th[0] or 0.0) / 100.0)
            h_hi = rated * (1.0 + (th[1] or 0.0) / 100.0)
            ax.plot([q_lo, q_hi], [rated, rated], color="#B42318", lw=1.4, ls="--", zorder=4)
            ax.plot([qg_r, qg_r], [h_lo, h_hi], color="#B42318", lw=1.4, ls="--", zorder=4)
            xs.extend([q_lo, q_hi, qg_r]); ys.extend([rated, h_lo, h_hi])
        elif stand.rated_flow and rated:
            ax.scatter([stand.rated_flow], [rated], s=40, marker="s", c="#C47B16", zorder=4)
            xs.append(stand.rated_flow); ys.append(rated)
        # NFPA 20 points on the head plot only
        if fitkey == "H" and session.nfpa20 and stand.rated_flow and stand.rated_head:
            from .nfpa20 import nfpa_points
            for chk in nfpa_points(session, fits):
                h_psi = _head_psi(chk.h_limit_display * 0.3048, sg)
                ax.scatter([chk.q_display], [h_psi], s=36, marker="D", c="#1F6F73", zorder=4)
                xs.append(chk.q_display); ys.append(h_psi)
        if xs and ys:
            pad_x = max(1.0, (max(xs) - min(xs)) * 0.08)
            pad_y = max(0.5, (max(ys) - min(ys)) * 0.12)
            ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
            ax.set_ylim(max(0, min(ys) - pad_y), max(ys) + pad_y)
        ax.set_ylabel(ylab, fontsize=8)
    axes[-1].set_xlabel("Flow (GPM)", fontsize=8)
    fig.tight_layout(pad=0.25)
    fig.savefig(dest, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return dest


def _banner(c, W, H, title, g, status, initials: str = ""):
    m = 22
    top = H - 22
    _rect(c, m, top - 52, W - 2 * m, 52)
    _line(c, 230, top - 52, 230, top)
    _line(c, W - m - 118, top - 52, W - m - 118, top)
    _line(c, 230, top - 22, W - m - 118, top - 22)
    _center(c, (230 + W - m - 118) / 2, top - 15, title, size=11, bold=True)
    _text(c, 238, top - 36, "CUSTOMER:")
    _fit(c, 300, top - 36, g["customer"], 160, size=8)
    _text(c, 238, top - 48, "REMARKS:")
    _fit(c, 300, top - 48, g["remarks"], 160, size=7)
    # PE-style stamp in the status box
    _pe_stamp(c, W - m - 59, top - 26, status, initials)
    id_line = "  ·  ".join(x for x in (
        f"S/N {g.get('serial')}" if g.get("serial") else "",
        f"Trim {g.get('dia1')}" if g.get("dia1") else "",
        f"PN {g.get('imp1')}" if g.get("imp1") else "",
    ) if x)
    if id_line:
        _text(c, m + 6, top - 16, id_line, size=7)
    return top - 52


def _pe_stamp(c, cx, cy, status, initials):
    """Rectangular red seal with only the callout, sized to fit the header box."""
    wording = {
        "PASS": "Passed Test",
        "FAIL": "Retest Required",
        "INVALID": "Retest Required",
        "HOLD — retest": "Retest Required",
        "REVIEW": "Curve approval",
        "CUSTOMER WITNESS": "Witness Test",
    }.get(status or "", status or "REVIEW")
    red = (0.72, 0.16, 0.16)
    w, h = 90, 36
    x, y = cx - w / 2, cy - h / 2
    c.setStrokeColorRGB(*red)
    c.setLineWidth(1.6)
    c.roundRect(x, y, w, h, 4, stroke=1, fill=0)
    c.setLineWidth(0.6)
    c.roundRect(x + 2.5, y + 2.5, w - 5, h - 5, 3, stroke=1, fill=0)
    c.setFillColorRGB(*red)
    c.setFont("Helvetica-Bold", 9)
    c.drawCentredString(cx, cy - 3, wording.upper())


def _page1_header_block(c, session, g, y0):
    m = 22
    W = letter[0]
    _rect(c, m, y0 - 118, W - 2 * m, 118)
    _line(c, 232, y0 - 118, 232, y0)
    _line(c, 232, y0 - 36, W - m, y0 - 36)
    _line(c, 232, y0 - 78, W - m, y0 - 78)
    _line(c, 430, y0, 430, y0 - 36)
    _kv(c, 28, y0 - 14, "PUMP:", g["pump"], 48, max_w=150)
    _kv(c, 28, y0 - 28, "STAGES:", g["stages"], 48, max_w=40)
    for i, ch in enumerate("IMPELLER"):
        _text(c, 36, y0 - 48 - i * 9, ch, size=6)
    _kv(c, 58, y0 - 50, "NO 1:", g["imp1"], 40)
    _kv(c, 58, y0 - 64, "NO 2:", g["imp2"], 40)
    _kv(c, 58, y0 - 78, "NO 3:", g["imp3"], 40)
    _kv(c, 58, y0 - 94, "DIA 1:", g["dia1"], 40)
    _kv(c, 58, y0 - 108, "DIA 2:", g["dia2"], 40)
    _kv(c, 130, y0 - 108, "DIA 3:", g["dia3"], 40)
    _kv(c, 240, y0 - 14, "Test # :", g["test_no"], 50, max_w=130)
    _kv(c, 438, y0 - 14, "Test Grade:", g["grade"], 62, max_w=70)
    _kv(c, 240, y0 - 28, "Serial # :", g["serial"], 50, max_w=130)
    _kv(c, 438, y0 - 28, "SG:", g["sg"], 22)
    _kv(c, 280, y0 - 50, "Rated Flow:", g["rated_q"], 70)
    _text(c, 520, y0 - 50, "GPM")
    _kv(c, 280, y0 - 64, "Rated Head:", g["rated_h"], 70)
    _text(c, 520, y0 - 64, (session.stand.display_head_unit or "ft").upper())
    _kv(c, 280, y0 - 76, "Rated Speed:", g["rated_n"], 70)
    _text(c, 520, y0 - 76, "RPM")
    _kv(c, 280, y0 - 92, "TEST BY:", g["operator"], 62)
    _kv(c, 280, y0 - 104, "REVIEWED BY:", "", 72)
    _kv(c, 280, y0 - 114, "DATE:", g["date"], 40)
    return y0 - 118


def _draw_perf_page(c, session: TestSession, g: dict, fig_path: Path, status: str = "", initials: str = ""):
    W, H = letter
    m = 22
    y = _banner(c, W, H, g["test_type"] or "Select Type…", g, status or _status_text(session), initials)
    y = _page1_header_block(c, session, g, y)
    _rect(c, m, 36, W - 2 * m, y - 36)
    c.drawImage(str(fig_path), m + 4, 40, width=W - 2 * m - 8, height=y - 36 - 8,
                preserveAspectRatio=False, mask="auto")
    _text(c, m + 8, 24, "Witness Signature:")
    _center(c, W - m - 80, 24, "CERTIFIED TEST", bold=True)


def _draw_page1(c, session: TestSession, g: dict, fig_path: Path, status: str = "", initials: str = ""):
    W, H = letter
    m = 22
    title = "NPSH3 Datasheet" if session.stand.test_type == "npsh" else "Performance Datasheet"
    y = _banner(c, W, H, g["test_type"] or "Select Type…", g, status or _status_text(session), initials)
    y = _page1_header_block(c, session, g, y)
    chart_h = 210
    _rect(c, m, y - chart_h, W - 2 * m, chart_h)
    c.drawImage(str(fig_path), m + 6, y - chart_h + 6, width=W - 2 * m - 12, height=chart_h - 12,
                preserveAspectRatio=True, mask="auto")
    y = y - chart_h
    _rect(c, m, 22, W - 2 * m, y - 22)
    _rect(c, m, y - 16, W - 2 * m, 16)
    _center(c, W / 2, y - 12, title, size=10, bold=True)
    y = y - 16
    left, mid, right = m + 8, 200, 408
    _text(c, left, y - 12, "Test Info:", bold=True)
    _text(c, mid, y - 12, "Test Setup:", bold=True)
    _kv(c, left, y - 26, "Test Type:", g["test_type"], 58, max_w=100)
    _kv(c, left, y - 38, "Test #:", g["test_no"], 58, max_w=100)
    _kv(c, left, y - 50, "Test Date:", g["date"], 58, max_w=100)
    _kv(c, left, y - 62, "Operator:", g["operator"], 58, max_w=100)
    _text(c, left, y - 80, "Design Points:", bold=True)
    _kv(c, left, y - 94, "Flow Rate:", g["rated_q"], 58, max_w=90)
    _kv(c, left, y - 106, "Head:", g["rated_h"], 58, max_w=90)
    _kv(c, left, y - 118, "Speed:", g["rated_n"], 58, max_w=90)
    _kv(c, left, y - 130, "SG:", g["sg"], 58, max_w=90)
    _text(c, left, y - 148, "Pump Data:", bold=True)
    _kv(c, left, y - 162, "Model:", g["pump"], 58, max_w=100)
    _kv(c, left, y - 174, "Imp. 1 #:", g["imp1"], 58, max_w=100)
    _kv(c, left, y - 186, "Imp. 1 Dia:", g["dia1"], 58, max_w=90)
    _kv(c, left, y - 198, "Lateral:", g["lateral"], 58, max_w=90)
    _kv(c, left, y - 210, "Top Bowl PN:", g["top_bowl"], 70, max_w=80)
    _kv(c, mid, y - 26, "Flow meter:", g["flow_meter"], 72, max_w=120)
    _kv(c, mid, y - 38, "Disch. gauge:", g["pd_gauge"], 72, max_w=120)
    _kv(c, mid, y - 50, "Disch. pipe:", g["disch_pipe"], 72, max_w=120)
    _kv(c, mid, y - 62, "Suct. gauge:", g["ps_gauge"], 72, max_w=120)
    _kv(c, mid, y - 74, "Suct. pipe:", g["suct_pipe"], 72, max_w=120)
    _kv(c, mid, y - 86, "Lineshaft:", g["lineshaft"], 72, max_w=120)
    _text(c, mid, y - 106, "Environmental Data:", bold=True)
    temp = g.get("water_temp") or ""
    if not temp and session.points and session.points[0].reduced.temp_c is not None:
        temp = f"{session.points[0].reduced.temp_c * 9 / 5 + 32:.0f} F"
    elif temp and temp.replace(".", "", 1).isdigit():
        temp = f"{temp} F"
    _kv(c, mid, y - 120, "Atm (inHg):", g["atm"], 64, max_w=80)
    _kv(c, mid, y - 132, "Lab SG:", g["sg"], 48, max_w=80)
    _kv(c, mid, y - 144, "Water Temp:", temp, 64, max_w=80)
    tw = W - m - right
    c1, c2 = tw / 3, 2 * tw / 3
    _line(c, right, 22, right, y)
    _line(c, right + c1, 22, right + c1, y)
    _line(c, right + c2, 22, right + c2, y)
    _rect(c, right, y - 16, tw, 16)
    _center(c, right + c1 / 2, y - 12, "Raw", size=7, bold=True)
    nlab = g["rated_n"] or "0"
    if session.stand.test_type == "npsh":
        _center(c, right + (c1 + tw) / 2, y - 12, f"NPSH3 @ {nlab} rpm", size=7, bold=True)
        _center(c, right + c1 / 2, y - 28, "Speed", size=7)
        _center(c, right + c1 / 2, y - 37, "(RPM)", size=7)
        _center(c, right + (c1 + c2) / 2, y - 28, "Flow", size=7)
        _center(c, right + (c1 + c2) / 2, y - 37, "(GPM)", size=7)
        _center(c, right + (c2 + tw) / 2, y - 28, "NPSH3", size=7)
        _center(c, right + (c2 + tw) / 2, y - 37, "(ft)", size=7)
        rows = []
        for cl in cluster_npsh(session):
            if cl.npsh3_display is None:
                continue
            rows.append((_fmt(getattr(session, "display_rpm", None) or session.stand.rated_speed_rpm, 0), _fmt(cl.q_display, 1), _fmt(cl.npsh3_display, 2)))
    else:
        _center(c, right + (c1 + tw) / 2, y - 12, f"H-Q @ {nlab} rpm", size=7, bold=True)
        _center(c, right + c1 / 2, y - 28, "Speed", size=7)
        _center(c, right + c1 / 2, y - 37, "(RPM)", size=7)
        _center(c, right + (c1 + c2) / 2, y - 28, "Flow", size=7)
        _center(c, right + (c1 + c2) / 2, y - 37, "(GPM)", size=7)
        _center(c, right + (c2 + tw) / 2, y - 28, "Head", size=7)
        _center(c, right + (c2 + tw) / 2, y - 37, "(ft)", size=7)
        rows = []
        for p in session.points:
            if not p.reduced.include_in_curve:
                continue
            q = from_si_flow(p.reduced.q_corr_m3s, "gpm") if p.reduced.q_corr_m3s is not None else None
            h = from_si_length(p.reduced.h_corr_m, "ft") if p.reduced.h_corr_m is not None else None
            rows.append((_fmt(getattr(session, "display_rpm", None) or p.reduced.n_rpm, 0), _fmt(q, 1), _fmt(h, 1)))
    yy = y - 52
    for n, q, h in rows[:14]:
        _center(c, right + c1 / 2, yy, n, size=7)
        _center(c, right + (c1 + c2) / 2, yy, q, size=7)
        _center(c, right + (c2 + tw) / 2, yy, h, size=7)
        yy -= 11


def _draw_page2(c, session: TestSession, g: dict, status: str = "", initials: str = ""):
    W, H = letter
    m = 22
    y = _banner(c, W, H, "Datasheet Report", g, status or _status_text(session), initials)
    box_h = 210
    _rect(c, m, y - box_h, W - 2 * m, box_h)
    col = [m + 8, 210, 400]
    _text(c, col[0], y - 12, "Test Info:", bold=True)
    _text(c, col[1], y - 12, "Pump Data:", bold=True)
    _text(c, col[2], y - 12, "Test Equipment:", bold=True)
    info = [
        ("Test Type:", g["test_type"]), ("Test #:", g["test_no"]), ("Test Date:", g["date"]),
        ("Operator:", g["operator"]), ("Test Grade:", g["grade"]), ("Design Points:", ""),
        ("Flow Rate:", g["rated_q"]), ("Head:", g["rated_h"]), ("Speed:", g["rated_n"]),
        ("SG:", g["sg"]), ("Efficiency:", ""),
        ("Power:", f"{session.stand.rated_power:g}" if session.stand.rated_power else ""), ("SF:", ""),
    ]
    pump = [
        ("Model:", g["pump"]), ("Imp. 1 #:", g["imp1"]), ("Imp. 2 #:", g["imp2"]), ("Imp. 3 #:", g["imp3"]),
        ("Imp. 1 Dia:", g["dia1"]), ("Imp. 2 Dia:", g["dia2"]), ("Imp. 3 Dia:", g["dia3"]),
        ("Imp. 1 Filing:", g["file1"]), ("Imp. Finish:", g["imp_finish"]),
        ("Lateral Setting:", g["lateral"]), ("Top Bowl PN:", g["top_bowl"]),
        ("Std. Bowl PN:", g["std_bowl"]), ("Bowl Shaft Dia:", g["bowl_shaft"]), ("Bowl Length:", g["bowl_len"]),
    ]
    equip = [
        ("Flow Line:", g["flow_line"]), ("Flow Meter Type:", g["flow_meter"]),
        ("Discharge Gauge:", g["pd_gauge"]), ("Suction Gauge:", g["ps_gauge"]),
        ("Speed Sensor:", g["speed_sensor"]), ("Test Column ID/L:", g["column"]),
        ("Line Shaft / ELS Tube Dia:", g["lineshaft"]), ("Suction Pipe Diameter:", g["suct_pipe"]),
        ("Dynamometer/Load Cell:", g["dyno"]), ("kW Meter:", g["kw_meter"]),
        ("Lab Motor HP-RPM:", g["lab_motor"]), ("Atm. Pressure (inHg):", g["atm"]),
        ("Lab SG:", g["sg"]),
        ("Vapor Pressure:", f"{session.stand.vapor_pressure_psia:g}" if session.stand.vapor_pressure_psia else ""),
    ]
    yy = y - 26
    for i in range(14):
        if i < len(info):
            lab, val = info[i]
            if lab == "Design Points:":
                _text(c, col[0], yy, lab, bold=True)
            else:
                _kv(c, col[0], yy, lab, val, 62)
        if i < len(pump):
            _kv(c, col[1], yy, pump[i][0], pump[i][1], 78)
        if i < len(equip):
            _kv(c, col[2], yy, equip[i][0], equip[i][1], 118)
        yy -= 12
    y = y - box_h
    nlab = f"{getattr(session, 'display_rpm', None) or g['rated_n'] or 0:.0f}"
    table_top, table_bot = y, 22
    _rect(c, m, table_bot, W - 2 * m, table_top - table_bot)
    mid = m + 318
    _line(c, mid, table_bot, mid, table_top)
    _rect(c, m, table_top - 16, mid - m, 16)
    _rect(c, mid, table_top - 16, W - m - mid, 16)
    _center(c, (m + mid) / 2, table_top - 11, "T E S T   R E A D I N G S", size=9, bold=True)
    _center(c, (mid + W - m) / 2, table_top - 11, f"P U M P   P E R F O R M A N C E   AT {nlab} RPM", size=8, bold=True)
    raw_heads = ["Flow Rate\n(GPM)", "Discharge\nPressure (PSIg)", "Suction Pressure\n(PSIg)",
                 "Test Speed\n(RPM)", "Input Torque\n(ft-lbs)"]
    perf_heads = ["Flow (GPM)", "TDH (ft)", "Power (HP)", "Efficiency (%)"]
    raw_w = [60, 68, 68, 58, 64]
    perf_w = [68, 58, 58, 66]
    _line(c, m, table_top - 40, W - m, table_top - 40)
    hx = m
    for lab, w in zip(raw_heads, raw_w):
        parts = lab.split("\n")
        _center(c, hx + w / 2, table_top - 26, parts[0], size=6)
        if len(parts) > 1:
            _center(c, hx + w / 2, table_top - 35, parts[1], size=6)
        hx += w
        _line(c, hx, table_bot, hx, table_top - 16)
    hx = mid
    for lab, w in zip(perf_heads, perf_w):
        _center(c, hx + w / 2, table_top - 30, lab, size=6)
        hx += w
        if hx < W - m - 2:
            _line(c, hx, table_bot, hx, table_top - 16)
    rows_raw, rows_perf = [], []
    sg = session.stand.specific_gravity
    src = [p for p in session.points if p.reduced.include_in_curve] or session.points
    for p in src:
        q = from_si_flow(p.reduced.q_m3s, "gpm") if p.reduced.q_m3s is not None else None
        qc = from_si_flow(p.reduced.q_corr_m3s, "gpm") if p.reduced.q_corr_m3s is not None else q
        rows_raw.append((
            _fmt(q, 1), _fmt(_psi(p.reduced.discharge_pa), 1), _fmt(_psi(p.reduced.suction_pa), 2),
            _fmt(p.reduced.n_rpm, 0), _fmt(_ftlb(p.reduced.torque_nm), 2),
        ))
        rows_perf.append((
            _fmt(qc, 1),
            _fmt(from_si_length(p.reduced.head_m, "ft") if p.reduced.head_m else None, 1),
            _fmt(from_si_length(p.reduced.h_corr_m, "ft") if p.reduced.h_corr_m else None, 1),
            _fmt(from_si_power(p.reduced.p_corr_w, "hp") if p.reduced.p_corr_w is not None else None, 2),
            _fmt(100.0 * p.reduced.eta_pump if p.reduced.eta_pump is not None else None, 1),
        ))
    yy = table_top - 52
    for i in range(20):
        if i < len(rows_raw):
            hx = m
            for val, w in zip(rows_raw[i], raw_w):
                _center(c, hx + w / 2, yy, val, size=7)
                hx += w
        if i < len(rows_perf):
            hx = mid
            for val, w in zip(rows_perf[i], perf_w):
                _center(c, hx + w / 2, yy, val, size=7)
                hx += w
        yy -= 11
        if yy < table_bot + 8:
            break


def _draw_mech_page(c, session: TestSession, g: dict, status: str = "", initials: str = ""):
    W, H = letter
    m = 22
    y = _banner(c, W, H, "Mechanical Run Test Data", g, status or _status_text(session), initials)
    box_h = 210
    _rect(c, m, y - box_h, W - 2 * m, box_h)
    col = [m + 8, 210, 400]
    _text(c, col[0], y - 12, "Test Info:", bold=True)
    _text(c, col[1], y - 12, "Pump Data:", bold=True)
    _text(c, col[2], y - 12, "Test Equipment:", bold=True)
    info = [
        ("Test Type:", "Mechanical Run"), ("Test #:", g["test_no"]), ("Test Date:", g["date"]),
        ("Operator:", g["operator"]), ("Test Grade:", g["grade"]), ("Design Points:", ""),
        ("Flow Rate:", g["rated_q"]), ("Head:", g["rated_h"]), ("Speed:", g["rated_n"]),
        ("SG:", g["sg"]), ("Efficiency:", ""),
        ("Power:", f"{session.stand.rated_power:g}" if session.stand.rated_power else ""), ("SF:", ""),
    ]
    pump = [
        ("Model:", g["pump"]), ("Imp. 1 #:", g["imp1"]), ("Imp. 2 #:", g["imp2"]), ("Imp. 3 #:", g["imp3"]),
        ("Imp. 1 Dia:", g["dia1"]), ("Imp. 2 Dia:", g["dia2"]), ("Imp. 3 Dia:", g["dia3"]),
        ("Imp. 1 Filing:", g["file1"]), ("Imp. Finish:", g["imp_finish"]),
        ("Lateral Setting:", g["lateral"]), ("Top Bowl PN:", g["top_bowl"]),
        ("Std. Bowl PN:", g["std_bowl"]), ("Bowl Shaft Dia:", g["bowl_shaft"]), ("Bowl Length:", g["bowl_len"]),
    ]
    equip = [
        ("Flow Line:", g["flow_line"]), ("Flow Meter Type:", g["flow_meter"]),
        ("Vibration Meter:", "X/Y/Z IEPE"), ("Bearing Temp Sensor:", "RTD"),
        ("Speed Sensor:", g["speed_sensor"]), ("Test Column ID/L:", g["column"]),
        ("Line Shaft Diameter:", g["lineshaft"]), ("Suction Pipe Diameter:", g["suct_pipe"]),
        ("Dynamometer/LoadCell:", g["dyno"]), ("kW Meter:", g["kw_meter"]),
        ("Lab Motor HP/RPM:", g["lab_motor"]), ("Atm. Pressure (inHg):", g["atm"]),
        ("Lab SG:", g["sg"]), ("Vapor Pressure:", ""),
    ]
    yy = y - 26
    for i in range(14):
        if i < len(info):
            lab, val = info[i]
            if lab == "Design Points:":
                _text(c, col[0], yy, lab, bold=True)
            else:
                _kv(c, col[0], yy, lab, val, 62)
        if i < len(pump):
            _kv(c, col[1], yy, pump[i][0], pump[i][1], 78)
        if i < len(equip):
            _kv(c, col[2], yy, equip[i][0], equip[i][1], 118)
        yy -= 12
    y = y - box_h
    nlab = g["rated_n"] or "0"
    table_top, table_bot = y, 22
    _rect(c, m, table_bot, W - 2 * m, table_top - table_bot)
    mid = m + 250
    _line(c, mid, table_bot, mid, table_top)
    _rect(c, m, table_top - 16, mid - m, 16)
    _rect(c, mid, table_top - 16, W - m - mid, 16)
    _center(c, (m + mid) / 2, table_top - 11, f"P U M P   P E R F O R M A N C E   AT {nlab} RPM", size=8, bold=True)
    _center(c, (mid + W - m) / 2, table_top - 11, "M E C H A N I C A L   D A T A", size=8, bold=True)
    left_h = ["Flow Rate (GPM)", "TDH (PSI)", "Power (HP)", "Efficiency(%)"]
    right_h = ["Bearing #1\nTemp (F)", "Bearing #2\nTemp (F)", "Vibration X\n(IPS)", "Vibration Y\n(IPS)", "Vibration Z\n(IPS)"]
    lw = [62, 58, 58, 72]
    rw = [64, 64, 62, 62, 66]
    _line(c, m, table_top - 40, W - m, table_top - 40)
    hx = m
    for lab, w in zip(left_h, lw):
        _center(c, hx + w / 2, table_top - 30, lab, size=6)
        hx += w
        _line(c, hx, table_bot, hx, table_top - 16)
    hx = mid
    for lab, w in zip(right_h, rw):
        parts = lab.split("\n")
        _center(c, hx + w / 2, table_top - 26, parts[0], size=6)
        if len(parts) > 1:
            _center(c, hx + w / 2, table_top - 35, parts[1], size=6)
        hx += w
        if hx < W - m - 1:
            _line(c, hx, table_bot, hx, table_top - 16)
    sg = session.stand.specific_gravity
    src = session.points
    yy = table_top - 52
    for p in src[:20]:
        q = from_si_flow(p.reduced.q_corr_m3s, "gpm") if p.reduced.q_corr_m3s is not None else None
        left = (
            _fmt(q, 1),
            _fmt(_head_psi(p.reduced.h_corr_m, sg), 2),
            _fmt(from_si_power(p.reduced.p_corr_w, "hp") if p.reduced.p_corr_w is not None else None, 2),
            _fmt(100.0 * p.reduced.eta_pump if p.reduced.eta_pump is not None else None, 1),
        )
        t1 = _temp_mean(p, "bearing_temp")
        t2 = _temp_mean(p, "casing_temp")
        right = (
            _fmt(t1, 1), _fmt(t2, 1),
            _fmt(_axis_rms(p, "vib_x"), 3),
            _fmt(_axis_rms(p, "vib_y"), 3),
            _fmt(_axis_rms(p, "vib_z"), 3),
        )
        hx = m
        for val, w in zip(left, lw):
            _center(c, hx + w / 2, yy, val, size=7)
            hx += w
        hx = mid
        for val, w in zip(right, rw):
            _center(c, hx + w / 2, yy, val, size=7)
            hx += w
        yy -= 11
        if yy < table_bot + 8:
            break


def _draw_calc_pages(c, session: TestSession, g: dict):
    W, H = letter
    m = 22
    # page 1 of 3
    y = _banner(c, W, H, "Hydraulic Calculations", g, status or _status_text(session), initials)
    _rect(c, m, 22, W - 2 * m, y - 22)
    _rect(c, m, y - 16, W - 2 * m, 16)
    _text(c, m + 8, y - 12, "1. Constants:", bold=True)
    y = y - 16
    _kv(c, m + 10, y - 14, "PI", "3.1415926", 40)
    _kv(c, m + 10, y - 26, "g", "32.174 ft/s^2", 40)
    _kv(c, m + 10, y - 38, "T ref", "70 Deg F", 40)
    _kv(c, 220, y - 14, "Tc (H2O)", "647.096 Deg K", 60)
    _kv(c, 220, y - 26, "Pc (H2O)", "22.064 Mpa", 60)
    _line(c, m, y - 48, W - m, y - 48)
    _rect(c, m, y - 64, W - 2 * m, 16)
    _text(c, m + 8, y - 60, "2. Flow Rate", bold=True)
    _text(c, m + 18, y - 80, "2.1 Inputs:", bold=True)
    _text(c, m + 18, y - 96, "Included points used on the published curve:", size=8)
    yy = y - 112
    _text(c, m + 18, yy, "Point", size=7, bold=True)
    _text(c, m + 80, yy, "Q (gpm)", size=7, bold=True)
    _text(c, m + 150, yy, "Ps (psig)", size=7, bold=True)
    _text(c, m + 220, yy, "Pd (psig)", size=7, bold=True)
    _text(c, m + 290, yy, "N (rpm)", size=7, bold=True)
    _text(c, m + 350, yy, "TDH (ft)", size=7, bold=True)
    yy -= 12
    for p in session.points:
        if not p.reduced.include_in_curve:
            continue
        q = from_si_flow(p.reduced.q_m3s, "gpm") if p.reduced.q_m3s is not None else None
        h = from_si_length(p.reduced.head_m, "ft") if p.reduced.head_m is not None else None
        _text(c, m + 18, yy, p.point_id, size=7)
        _text(c, m + 80, yy, _fmt(q, 2), size=7)
        _text(c, m + 150, yy, _fmt(_psi(p.reduced.suction_pa), 2), size=7)
        _text(c, m + 220, yy, _fmt(_psi(p.reduced.discharge_pa), 2), size=7)
        _text(c, m + 290, yy, _fmt(p.reduced.n_rpm, 0), size=7)
        _text(c, m + 350, yy, _fmt(h, 2), size=7)
        yy -= 11
        if yy < 40:
            break
    _center(c, W - m - 40, 28, "pg 1 of 3", size=8)
    c.showPage()
    y = _banner(c, W, H, "Hydraulic Calculations", g, status or _status_text(session), initials)
    _rect(c, m, 22, W - 2 * m, y - 22)
    _text(c, m + 12, y - 20, "2.2  Q = A v   and tap velocity heads  v^2 / 2g  are computed in the disposition tool.", size=8)
    _text(c, m + 12, y - 36, "Darcy friction  hf = f (L/D) v^2/2g  plus minor K v^2/2g  from the ShopTech path.", size=8)
    _text(c, m + 12, y - 52, "Closed suction:  H = (hd + hJd) − (hs − hJs).   Open VT:  H = hd + hJd + hJs.", size=8)
    _text(c, m + 12, y - 68, "This sheet is the customer-facing remainder of the shop calculation form.", size=8)
    _center(c, W - m - 40, 28, "pg 2 of 3", size=8)
    c.showPage()
    y = _banner(c, W, H, "Hydraulic Calculations", g, status or _status_text(session), initials)
    _rect(c, m, 22, W - 2 * m, y - 22)
    _text(c, m + 12, y - 20, "3.  Affinity to rated speed when a tach channel exists:  Q∝n,  H∝n²,  P∝n³.", size=8)
    _text(c, m + 12, y - 36, "4.  Efficiency  η = ρ g Q H / Pshaft.", size=8)
    _center(c, W - m - 40, 28, "pg 3 of 3", size=8)


def write_rework_form(
    session,
    path: str | Path,
    rework: list[str],
    note: str = "",
    program_result: str = "",
    program_details: str = "",
) -> None:
    """Simple shop rework form. Replace with the official form later."""
    path = Path(path)
    c = canvas.Canvas(str(path), pagesize=letter)
    w, h = letter
    meta = session.raw_meta or {}
    st = meta.get("shoptech") or {}

    c.setFont("Helvetica-Bold", 16)
    c.drawString(40, h - 50, "SHOP REWORK INSTRUCTIONS")
    c.setFont("Helvetica", 10)
    c.drawString(40, h - 70, "Generated from test disposition. Replace with official form.")

    y = h - 100
    fields = [
        ("Customer", meta.get("customer") or st.get("CUSTOMER NAME") or ""),
        ("Order", meta.get("shop_tech") or st.get("ORDER NUMBER") or ""),
        ("Model", meta.get("model") or st.get("MODEL") or session.stand.name),
        ("Test type", session.stand.test_type),
        ("Program result", program_result),
        ("Details", program_details),
    ]
    c.setFont("Helvetica", 11)
    for label, value in fields:
        c.setFont("Helvetica-Bold", 11)
        c.drawString(40, y, f"{label}:")
        c.setFont("Helvetica", 11)
        c.drawString(140, y, str(value)[:90])
        y -= 18

    y -= 10
    c.setFont("Helvetica-Bold", 12)
    c.drawString(40, y, "Rework actions")
    y -= 20
    c.setFont("Helvetica", 11)
    if rework:
        for item in rework:
            if isinstance(item, dict):
                label = item.get("action", "")
                if item.get("amount_lower") is not None:
                    label = (
                        f"{label}  upper {item.get('amount', 0):.5f} in"
                        f"  lower {item['amount_lower']:.5f} in"
                    )
                elif item.get("amount"):
                    label = f"{label}  {item['amount']:.5f} in"
            else:
                label = str(item)
            c.drawString(50, y, f"☐  {label}")
            y -= 18
    else:
        c.drawString(50, y, "(none selected)")
        y -= 18

    y -= 10
    c.setFont("Helvetica-Bold", 12)
    c.drawString(40, y, "Notes")
    y -= 16
    c.setFont("Helvetica", 11)
    text = note or "(none)"
    for line in text.splitlines() or [text]:
        c.drawString(50, y, line[:100])
        y -= 14
        if y < 60:
            break

    c.setFont("Helvetica", 9)
    c.drawString(40, 40, "Shop signature: ______________________   Date: ______________")
    c.showPage()
    c.save()


def write_report(
    session: TestSession,
    path: str | Path,
    include_datasheets: bool = False,
    include_calcs: bool = False,
    stamp: str = "",
    initials: str = "",
) -> Path:
    path = Path(path)
    tmp = path.parent / f".{path.stem}_figs"
    tmp.mkdir(exist_ok=True)
    g = _g(session)
    status = stamp or _status_text(session)
    c = canvas.Canvas(str(path), pagesize=letter)
    c.setTitle(f"Test report — {g['pump']}")
    ttype = session.stand.test_type
    if ttype == "mechanical_run":
        _draw_mech_page(c, session, g, status, initials)
    elif ttype == "npsh":
        fig = _chart_png(session, tmp / "curve.png")
        _draw_page1(c, session, g, fig, status, initials)
    else:
        fig = _perf_charts_png(session, tmp / "perf.png")
        _draw_perf_page(c, session, g, fig, status, initials)
    if include_datasheets and ttype != "mechanical_run":
        c.showPage()
        _draw_page2(c, session, g, status, initials)
    if include_calcs:
        c.showPage()
        _draw_calc_pages(c, session, g, status, initials)
    c.save()
    return path
