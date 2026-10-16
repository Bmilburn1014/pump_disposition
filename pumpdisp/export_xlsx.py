"""Export a lean workbook testers can still tweak, plus a customer-facing sheet."""

from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.chart import LineChart, Reference, ScatterChart, Series
from openpyxl.utils import get_column_letter
from openpyxl.chart.marker import Marker
from openpyxl.chart.shapes import GraphicalProperties
from openpyxl.drawing.line import LineProperties

from .curve import GuaranteeResult, fit_session
from .hydraulics import display_row
from .models import TestSession
from .units import from_si_flow, from_si_length, from_si_power


HDR = Font(bold=True, color="FFFFFF")
HDR_FILL = PatternFill("solid", fgColor="1F4E79")
FAIL_FILL = PatternFill("solid", fgColor="F4C7C3")
WARN_FILL = PatternFill("solid", fgColor="FCE8B2")
OK_FILL = PatternFill("solid", fgColor="D9EAD3")
THIN = Border(
    left=Side(style="thin", color="BFBFBF"),
    right=Side(style="thin", color="BFBFBF"),
    top=Side(style="thin", color="BFBFBF"),
    bottom=Side(style="thin", color="BFBFBF"),
)


def _style_header(ws, row: int, cols: int) -> None:
    for c in range(1, cols + 1):
        cell = ws.cell(row, c)
        cell.font = HDR
        cell.fill = HDR_FILL
        cell.alignment = Alignment(horizontal="center", wrap_text=True)


def _autosize(ws, min_w=12, max_w=28) -> None:
    for col in ws.columns:
        letter = get_column_letter(col[0].column)
        width = min(max((len(str(c.value)) if c.value is not None else 0) for c in col) + 3, max_w)
        ws.column_dimensions[letter].width = max(min_w, width)


def export_workbook(session: TestSession, path: str | Path, guarantee: GuaranteeResult | None = None) -> Path:
    path = Path(path)
    wb = Workbook()
    stand = session.stand
    fits = fit_session(session)

    # --- Cover / metadata ---
    cover = wb.active
    cover.title = "Test"
    cover["A1"] = "Centrifugal pump test disposition"
    cover["A1"].font = Font(bold=True, size=16, color="1F4E79")
    rows = [
        ("Source", session.source_path),
        ("Stand", stand.name),
        ("Pump family", stand.pump_family),
        ("Test type", stand.test_type),
        ("Stages", stand.stages),
        ("Acceptance grade", stand.acceptance_grade),
        ("Rated speed rpm", stand.rated_speed_rpm),
        ("Rated flow", f"{stand.rated_flow} {stand.rated_flow_unit}" if stand.rated_flow else ""),
        ("Rated head", f"{stand.rated_head} {stand.rated_head_unit}" if stand.rated_head else ""),
        ("Specific gravity", stand.specific_gravity),
        ("Fit degree", session.fit_degree),
        ("Notes", session.notes),
        ("Unused DAQ keys (truncated)", ", ".join(session.unused_keys[:40])),
        ("Missing channels", ", ".join(session.missing_keys)),
    ]
    cover["A3"] = "Field"
    cover["B3"] = "Value"
    _style_header(cover, 3, 2)
    for i, (k, v) in enumerate(rows, start=4):
        cover.cell(i, 1, k)
        cover.cell(i, 2, v)
    for k, v in list(session.raw_meta.items())[:80]:
        if isinstance(v, (list, dict)):
            continue
        r = cover.max_row + 1
        cover.cell(r, 1, k)
        cover.cell(r, 2, v)
    _autosize(cover, 18, 60)

    # --- Disposition table ---
    ws = wb.create_sheet("Points")
    headers = [
        "Point",
        "Auto valid",
        "User valid",
        "Include in curve",
        f"Q ({stand.display_flow_unit})",
        f"H ({stand.display_head_unit})",
        f"P ({stand.display_power_unit})",
        "Efficiency %",
        "Speed rpm",
        f"NPSHA ({stand.display_head_unit})",
        f"Inlet loss ({stand.display_head_unit})",
        f"Outlet loss ({stand.display_head_unit})",
        "Worst flag",
        "Flags",
        "User note",
    ]
    ws.append(headers)
    _style_header(ws, 1, len(headers))
    for p in session.points:
        row = display_row(p, stand)
        user = "" if p.validity.user_valid is None else p.validity.user_valid
        values = [
            p.point_id,
            p.validity.auto_valid,
            user,
            p.reduced.include_in_curve,
            row["Q"],
            row["H"],
            row["P"],
            row["eta_pct"],
            row["N_rpm"],
            row["NPSHA"],
            row["loss_s"],
            row["loss_d"],
            p.validity.worst,
            row["flags"],
            p.validity.user_note,
        ]
        ws.append(values)
        r = ws.max_row
        fill = OK_FILL if p.validity.worst == "ok" else WARN_FILL if p.validity.worst == "warn" else FAIL_FILL
        for c in range(1, len(headers) + 1):
            ws.cell(r, c).border = THIN
            if c in (2, 13):
                ws.cell(r, c).fill = fill
        for c in (5, 6, 7, 8, 9, 10, 11, 12):
            ws.cell(r, c).number_format = "0.00"
    _autosize(ws, 14, 36)
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"
    ws.freeze_panes = "A2"

    # --- Waveform metrics ---
    wm = wb.create_sheet("Waveform QA")
    wm.append(["Point", "Channel", "N", "Mean", "Std", "Min", "Max", "Amp % of mean", "Drift %", "HF ratio", "Flat frac", "Spike frac"])
    _style_header(wm, 1, 12)
    for p in session.points:
        for ch, m in p.waveform_metrics.items():
            wm.append(
                [
                    p.point_id,
                    ch,
                    m.get("n"),
                    m.get("mean"),
                    m.get("std"),
                    m.get("min"),
                    m.get("max"),
                    m.get("amp_pct"),
                    m.get("drift_pct"),
                    m.get("hf_ratio"),
                    m.get("flat_frac"),
                    m.get("spike_frac"),
                ]
            )
    _autosize(wm)

    # --- Fitted curve samples (customer sheet source) ---
    curve = wb.create_sheet("Fitted curve")
    curve.append(
        [
            f"Q ({stand.display_flow_unit})",
            f"H fit ({stand.display_head_unit})",
            f"P fit ({stand.display_power_unit})",
            "eta fit %",
        ]
    )
    _style_header(curve, 1, 4)
    hfit = fits.get("H")
    pfit = fits.get("P")
    efit = fits.get("eta")
    grid = None
    if hfit is not None:
        grid = hfit.q_grid
    elif pfit is not None:
        grid = pfit.q_grid
    if grid is not None:
        for q in grid:
            hq = float(__import__("numpy").interp(q, hfit.q_grid, hfit.y_grid)) if hfit is not None else None
            pq = float(__import__("numpy").interp(q, pfit.q_grid, pfit.y_grid)) if pfit is not None else None
            eq = float(__import__("numpy").interp(q, efit.q_grid, efit.y_grid)) if efit is not None else None
            curve.append(
                [
                    from_si_flow(float(q), stand.display_flow_unit),
                    from_si_length(hq, stand.display_head_unit) if hq is not None else None,
                    from_si_power(pq, stand.display_power_unit) if pq is not None else None,
                    100.0 * eq if eq is not None else None,
                ]
            )
    _autosize(curve)

    # --- Customer-facing summary ---
    cust = wb.create_sheet("Customer curve")
    cust["A1"] = "Performance curve data — review before issue"
    cust["A1"].font = Font(bold=True, size=14, color="1F4E79")
    cust["A3"] = "These values are the fitted curve through included test points after speed correction."
    cust["A5"] = "Point data used"
    headers2 = ["Point", f"Q ({stand.display_flow_unit})", f"H ({stand.display_head_unit})", f"P ({stand.display_power_unit})", "eta %"]
    for i, h in enumerate(headers2, start=1):
        cust.cell(6, i, h)
    _style_header(cust, 6, 5)
    r = 7
    for p in session.points:
        if not p.reduced.include_in_curve:
            continue
        row = display_row(p, stand)
        cust.cell(r, 1, p.point_id)
        cust.cell(r, 2, row["Q"])
        cust.cell(r, 3, row["H"])
        cust.cell(r, 4, row["P"])
        cust.cell(r, 5, row["eta_pct"])
        r += 1
    if guarantee is not None:
        cust.cell(r + 1, 1, "Guarantee check")
        cust.cell(r + 1, 1).font = Font(bold=True)
        cust.cell(r + 2, 1, f"Grade {guarantee.grade}")
        cust.cell(r + 3, 1, "H at QG pass")
        cust.cell(r + 3, 2, guarantee.h_pass)
        cust.cell(r + 4, 1, "Q at HG pass")
        cust.cell(r + 4, 2, guarantee.q_pass)
        cust.cell(r + 5, 1, "Power pass")
        cust.cell(r + 5, 2, guarantee.p_pass)
        cust.cell(r + 6, 1, "Efficiency pass")
        cust.cell(r + 6, 2, guarantee.eta_pass)
        cust.cell(r + 7, 1, guarantee.notes)
    _autosize(cust, 16, 28)

    # Scatter of included points on Points sheet
    npts = len(session.points)
    if npts >= 2:
        chart = ScatterChart()
        chart.title = "H-Q included points"
        chart.x_axis.title = f"Q ({stand.display_flow_unit})"
        chart.y_axis.title = f"H ({stand.display_head_unit})"
        chart.style = 10
        xref = Reference(ws, min_col=5, min_row=2, max_row=1 + npts)
        yref = Reference(ws, min_col=6, min_row=1, max_row=1 + npts)
        s = Series(yref, xvalues=xref, title="H")
        s.marker = Marker(symbol="circle", size=8)
        s.graphicalProperties.line.noFill = True
        chart.series.append(s)
        chart.legend = None
        ws.add_chart(chart, "Q2")

    # --- Losses / NPSH / Mechanical ---
    from .mechanical import assess_mechanical
    from .npsh import npsh3_by_flow

    loss_ws = wb.create_sheet("Losses")
    loss_ws.append(["Point", "Element", "Kind", "K", "V_ref m/s", "Loss m"])
    _style_header(loss_ws, 1, 6)
    wrote = False
    for p in session.points:
        for d in p.reduced.loss_details or []:
            loss_ws.append([p.point_id, d.get("label"), d.get("kind"), d.get("k"), d.get("v_ref_m_s"), d.get("loss_m")])
            wrote = True
    if not wrote:
        loss_ws.append(["—", "No tap-to-flange geometry in this file (ShopTech lengths were 0)", "", "", "", ""])
    _autosize(loss_ws)

    npsh_ws = wb.create_sheet("NPSH")
    npsh_ws["A1"] = f"NPSH3 — {stand.npsh_drop_pct:g}% head drop, suction-throttle method"
    npsh_ws["A1"].font = Font(bold=True, size=12, color="1F4E79")
    npsh_ws["A2"] = (
        "Multistage: uses first-stage head when that channel exists; otherwise total H / stages."
    )
    npsh_ws.append(["Flow cluster", f"Q ({stand.display_flow_unit})", f"H0 ({stand.display_head_unit})",
                    f"NPSH3 ({stand.display_head_unit})", "First-stage used", "N points", "Notes"])
    _style_header(npsh_ws, 3, 7)
    if stand.test_type != "npsh":
        npsh_ws.cell(4, 1, "TDMS TestType is not NPSH. Rows below are NPSHA at each performance point.")
    for r in npsh3_by_flow(session):
        npsh_ws.append([r.flow_label, r.q_display, r.h0_display, r.npsh3_display,
                        r.used_first_stage, r.n_points, r.notes])
    npsh_ws.append([])
    npsh_ws.append(["Point", f"Q ({stand.display_flow_unit})", f"H ({stand.display_head_unit})",
                    f"NPSHA ({stand.display_head_unit})", "Valve %"])
    for p in session.points:
        row = display_row(p, stand)
        npsh_ws.append([p.point_id, row["Q"], row["H"], row["NPSHA"], p.reduced.valve_pct])
    _autosize(npsh_ws, 16, 42)

    mech = assess_mechanical(session)
    mws = wb.create_sheet("Mechanical")
    mws["A1"] = "HI 14.6 Appendix E mechanical run"
    mws["A1"].font = Font(bold=True, size=12, color="1F4E79")
    mws["A3"] = mech.summary
    mws["A3"].alignment = Alignment(wrap_text=True)
    mws.merge_cells("A3:F5")
    mws["A7"] = "Channel"
    mws.append(["Channel", "Required", "Present in TDMS", "Mean", "Unit", "Note"])
    _style_header(mws, 8, 6)
    for item in mech.items:
        mws.append([item.label, item.required, item.present, item.mean, item.unit, item.note])
    mws.append([])
    mws.append(["Purchase / wire next", ", ".join(mech.purchase_list) or "—"])
    mws.append(["Duration s", mech.duration_s, ">= 600 s?", mech.duration_ok])
    _autosize(mws, 16, 42)

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path
