"""Step 4 / 5 curve window.

Opened after the engineer confirms ShopTech and waveform data are usable.
Controls: fit degree, speed basis (rated vs as-run), head reference
(flange vs bowl for vertical turbine), NFPA overlay, and key-point readout.
Stamp dropdown writes the test log and the customer PDF.
"""

from __future__ import annotations

import math

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..curve import check_guarantee, eval_fit, fit_label, fit_poly, fit_session
from ..hi_tables import ACCEPTANCE_TOLERANCE
from ..losses import LossElement, path_loss_m, shoptech_loss_candidates
from ..nfpa20 import nfpa_points
from ..npsh import cluster_npsh
from ..report import write_report, write_rework_form
from ..test_log import append_stamp
from .rework_dialog import ReworkDialog
from ..units import from_si_flow, from_si_length, from_si_power, to_si_flow, to_si_length

LOSS_TYPES = [
    "sudden_expansion",
    "sudden_contraction",
    "pipe (friction)",
    "discharge_head (K)",
    "reducer",
    "expander",
]
LOSS_KIND_MAP = {
    "sudden_expansion": "sudden_expansion",
    "sudden_contraction": "sudden_contraction",
    "pipe (friction)": "pipe",
    "discharge_head (K)": "fitting_k",
    "reducer": "reducer",
    "expander": "expander",
}
KIND_TO_LABEL = {
    "sudden_expansion": "sudden_expansion",
    "sudden_contraction": "sudden_contraction",
    "pipe": "pipe (friction)",
    "column": "pipe (friction)",
    "fitting_k": "discharge_head (K)",
    "adaptor": "reducer",
    "reducer": "reducer",
    "expander": "expander",
}


def _spin(max_v, decimals, suffix) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(0, max_v)
    s.setDecimals(decimals)
    s.setSuffix(suffix)
    return s


# Fields that apply to each loss type. Others are greyed out.
LOSS_FIELDS = {
    "sudden_expansion":     {"d", "d2"},
    "sudden_contraction":   {"d", "d2"},
    "pipe (friction)":      {"d", "length"},
    "discharge_head (K)":   {"d", "k"},
    "reducer":              {"d", "d2", "angle"},
    "expander":             {"d", "d2", "angle"},
}


def _apply_field_state(fields: dict) -> None:
    active = LOSS_FIELDS.get(fields["kind"].currentText(), {"d"})
    for key in ("d", "d2", "length", "k", "angle"):
        box = fields[key]
        on = key in active
        box.setEnabled(on)
        if on:
            box.setStyleSheet("")
            box.setButtonSymbols(QDoubleSpinBox.UpDownArrows)
        else:
            box.setStyleSheet(
                "QDoubleSpinBox { background: #E6E9ED; color: #9AA3AD; "
                "border: 1px solid #D5DBE1; }"
                "QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { width: 0; }"
            )
            box.setButtonSymbols(QDoubleSpinBox.NoButtons)


def _loss_form(parent, prefill: LossElement | None = None) -> tuple[QWidget, dict]:
    """Same form used by manual and ShopTech dialogs. Returns widget + field refs."""
    w = QWidget(parent)
    form = QFormLayout(w)
    form.setContentsMargins(0, 0, 0, 0)
    kind = QComboBox()
    kind.addItems(LOSS_TYPES)
    d = _spin(120, 2, " in")
    d2 = _spin(120, 2, " in")
    length = _spin(500, 1, " ft")
    k = _spin(50, 2, "")
    angle = _spin(180, 0, " °")
    if prefill is not None:
        label = KIND_TO_LABEL.get(prefill.kind, "pipe (friction)")
        i = kind.findText(label)
        if i >= 0:
            kind.setCurrentIndex(i)
        d.setValue(prefill.inside_diameter or 0.0)
        d2.setValue(prefill.downstream_diameter or 0.0)
        length.setValue(prefill.length or 0.0)
        k.setValue(prefill.k or 0.0)
        angle.setValue(prefill.included_angle_deg or 0.0)
    form.addRow("Type", kind)
    form.addRow("Diameter", d)
    form.addRow("Downstream diameter", d2)
    form.addRow("Length (friction)", length)
    form.addRow("K (fitting / head)", k)
    form.addRow("Included angle", angle)
    fields = {"kind": kind, "d": d, "d2": d2, "length": length, "k": k, "angle": angle}
    kind.currentIndexChanged.connect(lambda: _apply_field_state(fields))
    _apply_field_state(fields)
    return w, fields


def _elem_from_fields(fields: dict, label: str) -> LossElement:
    active = LOSS_FIELDS.get(fields["kind"].currentText(), {"d"})
    return LossElement(
        kind=LOSS_KIND_MAP[fields["kind"].currentText()],
        label=label,
        inside_diameter=fields["d"].value() if "d" in active else 0.0,
        downstream_diameter=fields["d2"].value() if "d2" in active else 0.0,
        diameter_unit="in",
        length=fields["length"].value() if "length" in active else 0.0,
        length_unit="ft",
        k=fields["k"].value() if "k" in active else 0.0,
        included_angle_deg=fields["angle"].value() if "angle" in active else 0.0,
    )
def _max_eta_anderson(ns: float, q_gpm: float, n_rpm: float) -> float | None:
    """Anderson maximum obtainable efficiency (fraction) from Ns and size.

    η = 0.94 − 0.08955·(Q/N)^0.21333 − 0.29·[log10(2286/Ns)]²
    Valid for Ns roughly 500–2500 (US). Returns fraction or None.
    """
    if ns <= 0 or q_gpm <= 0 or n_rpm <= 0:
        return None
    size = (q_gpm / n_rpm) ** 0.21333
    ns_term = math.log10(max(2286.0 / ns, 1e-6)) ** 2
    eta = 0.94 - 0.08955 * size - 0.29 * ns_term
    return max(0.0, min(0.94, eta))
NAVY = "#16324F"
TEAL = "#1F6F73"
AMBER = "#C47B16"
RED = "#B42318"

STAMPS = [
    "PASS",
    "FAIL",
    "INVALID",
    "REVIEW",
    "CUSTOMER WITNESS",
    "HOLD — retest",
]


class CurveWindow(QMainWindow):
    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.extra_losses: list[LossElement] = []
        self.setWindowTitle("Curve — Step 4 / 5")
        self.resize(1280, 860)
        self._build()
        self._redraw()

    def _build(self) -> None:
        root = QWidget()
        lay = QVBoxLayout(root)
        lay.setContentsMargins(12, 12, 12, 12)

        tools = QHBoxLayout()
        tools.addWidget(QLabel("FIT"))
        self.degree = QComboBox()
        self.degree.addItem("1 · Linear", 1)
        self.degree.addItem("2 · Quadratic", 2)
        self.degree.addItem("3 · Cubic", 3)
        self.degree.addItem("4 · Quartic", 4)
        idx = self.degree.findData(int(self.session.fit_degree or 2))
        self.degree.setCurrentIndex(idx if idx >= 0 else 1)
        self.degree.currentIndexChanged.connect(self._on_degree)
        tools.addWidget(self.degree)

        tools.addSpacing(16)
        tools.addWidget(QLabel("SPEED"))
        self.speed = QComboBox()
        self.speed.addItem("Rated speed (affinity)", "rated")
        self.speed.addItem("As-run speed", "asrun")
        self.speed.currentIndexChanged.connect(self._redraw)
        tools.addWidget(self.speed)
        self.rpm = QDoubleSpinBox()
        self.rpm.setRange(100, 10000)
        self.rpm.setDecimals(0)
        self.rpm.setSuffix(" rpm")
        rated = self.session.stand.rated_speed_rpm or 1780
        self.rpm.setValue(float(rated))
        self.rpm.setToolTip("Affinity target speed. Q∝n, H∝n², P∝n³ from each point's as-run speed.")
        self.rpm.valueChanged.connect(self._redraw)
        tools.addWidget(self.rpm)

        tools.addSpacing(12)
        tools.addWidget(QLabel("UNITS"))
        self.q_unit = QComboBox()
        self.q_unit.addItems(["gpm", "m3/h", "L/s", "cfs"])
        self.h_unit = QComboBox()
        self.h_unit.addItems(["ft", "m", "psi"])
        self.p_unit = QComboBox()
        self.p_unit.addItems(["hp", "kW"])
        for box, current in (
            (self.q_unit, self.session.stand.display_flow_unit),
            (self.h_unit, self.session.stand.display_head_unit),
            (self.p_unit, self.session.stand.display_power_unit),
        ):
            i = box.findText(current)
            if i >= 0:
                box.setCurrentIndex(i)
            box.currentIndexChanged.connect(self._redraw)
        tools.addWidget(self.q_unit)
        tools.addWidget(self.h_unit)
        tools.addWidget(self.p_unit)

        self.nfpa = QCheckBox("NFPA 20 points")
        self.nfpa.setChecked(bool(self.session.nfpa20))
        self.nfpa.stateChanged.connect(self._redraw)
        tools.addWidget(self.nfpa)
        tools.addStretch(1)
        lay.addLayout(tools)

        self.hi_verdict = QLabel("HI 14.6 —")
        self.hi_verdict.setWordWrap(True)
        self.hi_verdict.setAlignment(Qt.AlignCenter)
        self.hi_verdict.setMinimumHeight(48)
        self.hi_verdict.setStyleSheet(
            "font-size:20px; font-weight:700; padding:8px 12px; border-radius:8px; "
            "background:#F4F6F8; color:#1B2A3A;"
        )
        lay.addWidget(self.hi_verdict)

        plots = QHBoxLayout()
        self.h_plot = pg.PlotWidget(title="Head")
        self.p_plot = pg.PlotWidget(title="Power")
        self.e_plot = pg.PlotWidget(title="Efficiency")
        for p in (self.h_plot, self.p_plot, self.e_plot):
            p.setBackground("#F7F9FB")
            p.showGrid(x=True, y=True, alpha=0.25)
            p.setMinimumHeight(280)
        plots.addWidget(self.h_plot)
        plots.addWidget(self.p_plot)
        plots.addWidget(self.e_plot)
        lay.addLayout(plots, 1)

        self.eq = QLabel("")
        self.eq.setWordWrap(True)
        self.eq.setStyleSheet("color:#4A5A68; font-size:12px;")
        lay.addWidget(self.eq)

        self.flags = QLabel("")
        self.flags.setWordWrap(True)
        self.flags.setStyleSheet("color:#8A6A12; font-size:12px;")
        lay.addWidget(self.flags)

        self.notes = QLineEdit()
        self.notes.setPlaceholderText("Notes for the customer curve (prints under the curve)")
        lay.addWidget(self.notes)

        self.keys = QTableWidget(0, 6)
        self.keys.setHorizontalHeaderLabels(["Point", "Q", "Head", "Power", "η %", "NPSH"])
        self.keys.setMaximumHeight(180)
        self.keys.verticalHeader().setVisible(False)
        self.keys.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.keys)

        stamp_row = QHBoxLayout()
        stamp_row.addWidget(QLabel("STAMP"))
        self.stamp = QComboBox()
        self.stamp.addItems(STAMPS)
        stamp_row.addWidget(self.stamp)
        self.stamp_btn = QPushButton("Stamp, save log & PDF")
        self.stamp_btn.clicked.connect(self._stamp)
        stamp_row.addWidget(self.stamp_btn)
        stamp_row.addStretch(1)
        lay.addLayout(stamp_row)

        self.setCentralWidget(root)
        self._build_menu()

    def _build_menu(self) -> None:
        tools = self.menuBar().addMenu("&Tools")
        tools.addAction("Compare with prior test…", self._compare)
        tools.addAction("Show rework history", self._rework_history)

        losses = self.menuBar().addMenu("&Losses")
        losses.addAction("Apply ShopTech losses…", self._apply_shoptech_losses)
        losses.addAction("Add manual loss…", self._add_loss)
        losses.addAction("Clear added losses", self._clear_losses)
        self.loss_status = losses.addAction("Losses: none (bare head)")
        self.loss_status.setEnabled(False)

        trim = self.menuBar().addMenu("&Trim")
        trim.addAction("Use auto predicted trim", lambda: self._set_trim("auto"))
        trim.addAction("Use manual trim (radial)…", lambda: self._set_trim("radial"))
        trim.addAction("Use manual trim (conical)…", lambda: self._set_trim("conical"))
        trim.addSeparator()
        trim.addAction("Clear predicted trim", lambda: self._set_trim("none"))
        self._trim_mode = "none"
        self._trim_cut = 0.0
        self._trim_cut2 = 0.0

        guar = self.menuBar().addMenu("&Guarantees")
        guar.addAction("Set efficiency minimum…", self._set_eta_guarantee)
        guar.addAction("Set power maximum…", self._set_power_guarantee)
        guar.addSeparator()
        guar.addAction("Clear guarantees", self._clear_guarantees)
        self._eta_g = 0.0
        self._power_g = 0.0

    def _apply_shoptech_losses(self) -> None:
        st = (self.session.raw_meta or {}).get("shoptech") or {}
        candidates = shoptech_loss_candidates(st)
        if not candidates:
            QMessageBox.information(
                self,
                "ShopTech losses",
                "No usable loss values found in the ShopTech header "
                "(column length/ID, discharge head K, adaptors, flow line).",
            )
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Apply ShopTech losses")
        dlg.resize(520, 640)
        outer = QVBoxLayout(dlg)
        outer.addWidget(QLabel(
            "Each ShopTech loss is pre-filled. Check only the ones that apply to this test."
        ))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        host = QWidget()
        host_l = QVBoxLayout(host)
        cards = []
        for el in candidates:
            card = QFrame()
            card.setFrameShape(QFrame.StyledPanel)
            cl = QVBoxLayout(card)
            box = QCheckBox(el.label or el.kind)
            box.setChecked(False)
            cl.addWidget(box)
            form_w, fields = _loss_form(card, prefill=el)
            cl.addWidget(form_w)
            host_l.addWidget(card)
            cards.append((box, fields, el.label or el.kind))
        host_l.addStretch(1)
        scroll.setWidget(host)
        outer.addWidget(scroll, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        outer.addWidget(buttons)
        if dlg.exec() != QDialog.Accepted:
            return
        chosen = []
        for box, fields, label in cards:
            if box.isChecked():
                chosen.append(_elem_from_fields(fields, label))
        self.extra_losses = [e for e in self.extra_losses if not (e.label or "").startswith("ShopTech")]
        self.extra_losses.extend(chosen)
        self._refresh_loss_status()
        self._redraw()

    def _add_loss(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Add hydraulic loss")
        outer = QVBoxLayout(dlg)
        form_w, fields = _loss_form(dlg)
        outer.addWidget(form_w)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        outer.addWidget(buttons)
        if dlg.exec() != QDialog.Accepted:
            return
        self.extra_losses.append(_elem_from_fields(fields, fields["kind"].currentText()))
        self._refresh_loss_status()
        self._redraw()

    def _compare(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Prior test TDMS", "", "TDMS (*.tdms)")
        if not path:
            return
        from ..ingest import load_session
        prior = load_session(path)
        # Overlay prior head points in grey
        qs, hs = [], []
        for p in prior.points:
            if p.reduced.include_in_curve and p.reduced.q_m3s and p.reduced.head_m:
                qs.append(from_si_flow(p.reduced.q_m3s, self.q_unit.currentText()))
                hs.append(self._head_display(p.reduced.head_m))
        if qs:
            self.h_plot.plot(qs, hs, pen=None, symbol="x", symbolBrush="#888888", symbolSize=8)
            self.flags.setText((self.flags.text() + "  ·  " if self.flags.text() else "")
                               + f"Prior test overlaid ({Path(path).name})")

    def _predict_trim(self) -> None:
        # Target the middle of the selected HI head tolerance band.
        grade = (self.session.stand.acceptance_grade or "2B").upper()
        tol = ACCEPTANCE_TOLERANCE.get(grade, ACCEPTANCE_TOLERANCE["2B"])
        lo, hi = tol["H"]
        mid_pct = ((lo or 0.0) + (hi or 0.0)) / 2.0
        qg = self.session.stand.rated_flow
        hg = self.session.stand.rated_head
        if not qg or not hg:
            QMessageBox.information(self, "Trim", "Rated flow and head are required.")
            return
        from ..units import to_si_flow, to_si_length
        q_si = to_si_flow(qg, self.session.stand.rated_flow_unit)
        hg_si = to_si_length(hg, self.session.stand.rated_head_unit)
        target_si = hg_si * (1.0 + mid_pct / 100.0)
        q, h, _, _ = self._xy()
        if not q.size:
            QMessageBox.information(self, "Trim", "No accepted points to fit.")
            return
        from ..curve import fit_poly
        fit = fit_poly(q, h, int(self.session.fit_degree or 2))
        h_now = eval_fit(fit, q_si)
        if not h_now or h_now <= 0:
            QMessageBox.information(self, "Trim", "No head fit at rated flow.")
            return
        # Affinity: H ∝ D²
        ratio = (target_si / h_now) ** 0.5
        h_now_disp = self._head_display(h_now)
        target_disp = self._head_display(target_si)
        QMessageBox.information(
            self, "Trim prediction",
            f"Grade {grade}  ·  head tolerance {lo:+.0f}% to {hi:+.0f}%\n"
            f"Target (middle of band): {target_disp:.1f}  ({100 + mid_pct:.0f}% of rated)\n"
            f"Current head at rated: {h_now_disp:.1f}\n"
            f"Estimated diameter ratio: {ratio:.3f}\n"
            f"(H ∝ D²; engineer still decides the cut)",
        )

    def _rework_history(self) -> None:
        from ..test_log import DEFAULT_LOG
        import json
        if not DEFAULT_LOG.exists():
            QMessageBox.information(self, "History", "No test log yet.")
            return
        order = (self.session.raw_meta or {}).get("shop_tech") or ""
        lines = DEFAULT_LOG.read_text(encoding="utf-8").splitlines()
        hits = []
        for line in lines:
            try:
                row = json.loads(line)
            except Exception:
                continue
            if order and row.get("shop_tech") == order:
                hits.append(row)
        if not hits:
            QMessageBox.information(self, "History", "No prior stamps for this order.")
            return
        text = "\n".join(
            f"{r.get('ts','')}  {r.get('stamp','')}  rework={r.get('rework', [])}"
            for r in hits[-8:]
        )
        QMessageBox.information(self, "Rework history", text)

    def _clear_losses(self) -> None:
        self.extra_losses.clear()
        self._refresh_loss_status()
        self._redraw()

    def _refresh_loss_status(self) -> None:
        n = len(self.extra_losses)
        if not n:
            self.loss_status.setText("Losses: none (bare head)")
            return
        # Show the loss magnitude at rated flow so the engineer can confirm it applied
        qg = None
        if self.session.stand.rated_flow:
            from ..units import to_si_flow
            qg = to_si_flow(self.session.stand.rated_flow, self.session.stand.rated_flow_unit)
        loss_m = self._added_loss_m(qg) if qg else 0.0
        loss_disp = self._head_display(loss_m)
        unit = self.h_unit.currentText()
        self.loss_status.setText(
            f"Losses: {n} added  ·  {loss_disp:.2f} {unit} at rated"
        )

    def _head_display(self, h_m: float) -> float:
        unit = self.h_unit.currentText()
        if unit == "psi":
            rho = 1000.0 * (self.session.stand.specific_gravity or 1.0)
            pa = rho * 9.80665 * h_m
            from ..units import from_si_pressure
            return from_si_pressure(pa, "psi")
        return from_si_length(h_m, unit)

    def _bare_head(self, r) -> float | None:
        """Head with automatic ShopTech path losses removed. Losses are opt-in here."""
        if r.head_m is None:
            return None
        ld = r.loss_d_m or 0.0
        ls = r.loss_s_m or 0.0
        open_suction = self.session.stand.pump_family == "vertical_turbine" and not (
            self.session.stand.suction_path and self.session.stand.suction_path.populated()
        )
        if open_suction:
            return r.head_m - ld - ls
        return r.head_m - ld + ls

    def _added_loss_m(self, q_m3s: float) -> float:
        if not self.extra_losses or q_m3s is None:
            return 0.0
        from ..losses import LossPath
        path = LossPath(elements=list(self.extra_losses))
        return float(path_loss_m(path, q_m3s).get("loss_m") or 0.0)

    def _on_degree(self) -> None:
        self.session.fit_degree = int(self.degree.currentData())
        self._redraw()

    def _xy(self):
        """Included points in SI. Automatic losses stripped; optional losses added.
        Affinity uses the RPM spin box when speed mode is rated."""
        rated = self.speed.currentData() == "rated"
        target_rpm = float(self.rpm.value()) if rated else None
        qs, hs, ps, es = [], [], [], []
        for p in self.session.points:
            if not p.reduced.include_in_curve:
                continue
            r = p.reduced
            q = r.q_m3s
            h = self._bare_head(r)
            pw = r.power_w
            if rated and target_rpm and r.n_rpm and r.n_rpm > 1:
                ratio = target_rpm / r.n_rpm
                q = q * ratio if q is not None else None
                h = h * ratio**2 if h is not None else None
                pw = pw * ratio**3 if pw is not None else None
            if h is not None and q is not None and self.extra_losses:
                h = h + self._added_loss_m(q)
            # Efficiency is invariant under affinity; recompute from adjusted Q, H, P
            eta = None
            if q and h and pw and pw > 0:
                rho = r.density_kg_m3 or 1000.0
                eta = rho * 9.80665 * q * h / pw
            if q is None or h is None:
                continue
            qs.append(q)
            hs.append(h)
            ps.append(pw if pw is not None else np.nan)
            es.append(eta if eta is not None else np.nan)
        if not qs:
            return np.array([]), np.array([]), np.array([]), np.array([])
        order = np.argsort(qs)
        return (
            np.asarray(qs)[order],
            np.asarray(hs)[order],
            np.asarray(ps)[order],
            np.asarray(es)[order],
        )

    def _redraw(self) -> None:
        stand = self.session.stand
        q_unit = self.q_unit.currentText()
        h_unit = self.h_unit.currentText()
        p_unit = self.p_unit.currentText()
        q, h, p, e = self._xy()
        degree = int(self.session.fit_degree or 2)

        def _finite(x, y):
            m = np.isfinite(x) & np.isfinite(y)
            return x[m], y[m]

        hq = _finite(q, h)
        pq = _finite(q, p)
        eq = _finite(q, e)
        fits = {
            "H": fit_poly(*hq, degree) if hq[0].size else None,
            "P": fit_poly(*pq, degree) if pq[0].size else None,
            "eta": fit_poly(*eq, degree) if eq[0].size else None,
        }

        def scatter_fit(plot, xs, ys, fit, color, ylabel):
            plot.clear()
            plot.setLabel("bottom", f"Q ({q_unit})")
            plot.setLabel("left", ylabel)
            if xs.size:
                xd = [from_si_flow(float(v), q_unit) for v in xs]
                if "Head" in ylabel:
                    yd = [self._head_display(float(v)) for v in ys]
                elif "Power" in ylabel:
                    yd = [from_si_power(float(v), p_unit) if v == v else np.nan for v in ys]
                else:
                    yd = [float(v) * 100.0 if v == v else np.nan for v in ys]
                plot.plot(xd, yd, pen=None, symbol="o", symbolBrush=color, symbolSize=8)
            if fit is not None:
                qg = [from_si_flow(float(v), q_unit) for v in fit.q_grid]
                if "Head" in ylabel:
                    yg = [self._head_display(float(v)) for v in fit.y_grid]
                elif "Power" in ylabel:
                    yg = [from_si_power(float(v), p_unit) for v in fit.y_grid]
                else:
                    yg = [float(v) * 100.0 for v in fit.y_grid]
                plot.plot(qg, yg, pen=pg.mkPen(color, width=2))

        scatter_fit(self.h_plot, q, h, fits.get("H"), NAVY, f"Head ({h_unit})")
        scatter_fit(self.p_plot, q, p, fits.get("P"), TEAL, f"Power ({p_unit})")
        scatter_fit(self.e_plot, q, e, fits.get("eta"), "#5B3A6E", "Efficiency (%)")
        self._draw_eta_band(fits)

        self._draw_hi_target()
        self._draw_predicted_trim(fits)

        if self.nfpa.isChecked() and stand.rated_flow and stand.rated_head:
            for chk in nfpa_points(self.session, fits):
                if chk.h_actual_display is None:
                    continue
                self.h_plot.plot(
                    [chk.q_display], [chk.h_actual_display],
                    pen=None, symbol="s", symbolBrush=AMBER, symbolSize=10,
                )

        self.eq.setText(
            "   ·   ".join(
                fit_label(fits.get(k), k)
                for k in ("H", "P", "eta")
            )
            + (f"   ·   {self.loss_status.text()}" if self.extra_losses else "")
            + (f"   ·   Ns {self._ns:.0f}  ·  grey = max obtainable η {self._eta_max*100:.1f}% (0 to −2%)"
               if hasattr(self, "_ns") else "")
        )
        self._fill_keys(fits)
        self._update_verdict(fits)
        self._update_flags(fits)

    def _draw_eta_band(self, fits) -> None:
        """Grey band: 0% to −2% of Anderson max efficiency at BEP specific speed."""
        import math
        ef = fits.get("eta")
        hf = fits.get("H")
        if ef is None or hf is None or not ef.q_grid.size:
            return
        i = int(np.nanargmax(ef.y_grid))
        q_bep = float(ef.q_grid[i])
        h_bep = eval_fit(hf, q_bep)
        if h_bep is None or h_bep <= 0 or q_bep <= 0:
            return
        n_rpm = float(self.rpm.value()) if self.speed.currentData() == "rated" else (
            self.session.stand.rated_speed_rpm or 1780.0
        )
        q_gpm = from_si_flow(q_bep, "gpm")
        h_ft = from_si_length(h_bep, "ft")
        ns = n_rpm * math.sqrt(q_gpm) / (h_ft ** 0.75)
        eta_max = _max_eta_anderson(ns, q_gpm, n_rpm)
        if eta_max is None and self._eta_g <= 0:
            return
        peak = float(np.nanmax(ef.y_grid))
        if peak <= 0:
            return
        q_disp = [from_si_flow(float(v), self.q_unit.currentText()) for v in ef.q_grid]
        # If an efficiency guarantee is set, the grey shape becomes the
        # guarantee band using the HI 14.6 efficiency tolerance for the grade.
        if self._eta_g > 0:
            grade = (self.session.stand.acceptance_grade or "2B").upper()
            tol = ACCEPTANCE_TOLERANCE.get(grade, ACCEPTANCE_TOLERANCE["2B"])
            lo_pct, hi_pct = tol.get("eta", (-5.0, None))
            g = self._eta_g
            y_hi = [g + (hi_pct or 0.0)] * len(q_disp)
            y_lo = [max(0.0, g + (lo_pct or 0.0))] * len(q_disp)
            label = f"η guarantee {g:.1f}%  ± HI {grade}"
        else:
            scale = eta_max / peak
            y_hi = [float(v) * scale * 100.0 for v in ef.y_grid]
            y_lo = [max(0.0, y - 2.0) for y in y_hi]
            label = f"Max obtainable η  {eta_max*100:.1f}%\n(Ns {ns:.0f}, 0 to −2%)"
        fill = pg.FillBetweenItem(
            pg.PlotDataItem(q_disp, y_hi),
            pg.PlotDataItem(q_disp, y_lo),
            brush=pg.mkBrush(140, 140, 140, 70),
        )
        self.e_plot.addItem(fill)
        self.e_plot.plot(q_disp, y_hi, pen=pg.mkPen(110, 110, 110, 160, width=1.2))
        text = pg.TextItem(label, color=(90, 90, 90), anchor=(0, 1))
        text.setPos(q_disp[len(q_disp)//2], y_hi[len(y_hi)//2])
        self.e_plot.addItem(text)
        self._ns = ns
        self._eta_max = eta_max

    def _set_eta_guarantee(self) -> None:
        from PySide6.QtWidgets import QInputDialog
        val, ok = QInputDialog.getDouble(self, "Efficiency guarantee", "Minimum efficiency (%):", 0, 0, 100, 1)
        if ok:
            self._eta_g = val
            self._redraw()

    def _set_power_guarantee(self) -> None:
        from PySide6.QtWidgets import QInputDialog
        val, ok = QInputDialog.getDouble(self, "Power guarantee", "Maximum power (hp):", 0, 0, 10000, 1)
        if ok:
            self._power_g = val
            self._redraw()

    def _clear_guarantees(self) -> None:
        self._eta_g = 0.0
        self._power_g = 0.0
        self._redraw()

    def _set_trim(self, mode: str) -> None:
        if mode == "radial":
            from PySide6.QtWidgets import QInputDialog
            cut, ok = QInputDialog.getDouble(self, "Radial trim", "Cut (in):", 0.1, 0, 5, 2)
            if not ok:
                return
            self._trim_cut = cut
        elif mode == "conical":
            from PySide6.QtWidgets import QInputDialog
            upper, ok = QInputDialog.getDouble(self, "Conical trim", "Upper cut (in):", 0.1, 0, 5, 2)
            if not ok:
                return
            lower, ok = QInputDialog.getDouble(self, "Conical trim", "Lower cut (in):", 0.1, 0, 5, 2)
            if not ok:
                return
            self._trim_cut = upper
            self._trim_cut2 = lower
        self._trim_mode = mode
        self._redraw()

    def _trim_ratio(self) -> float | None:
        mode = getattr(self, "_trim_mode", "none")
        if mode == "none":
            return None
        if mode == "auto":
            grade = (self.session.stand.acceptance_grade or "2B").upper()
            tol = ACCEPTANCE_TOLERANCE.get(grade, ACCEPTANCE_TOLERANCE["2B"])
            lo, hi = tol["H"]
            mid = ((lo or 0.0) + (hi or 0.0)) / 2.0
            hg = self.session.stand.rated_head
            qg = self.session.stand.rated_flow
            if not hg or not qg:
                return None
            from ..units import to_si_flow, to_si_length
            q_si = to_si_flow(qg, self.session.stand.rated_flow_unit)
            target = to_si_length(hg, self.session.stand.rated_head_unit) * (1.0 + mid / 100.0)
            q, h, _, _ = self._xy()
            if not q.size:
                return None
            from ..curve import fit_poly
            fit = fit_poly(q, h, int(self.session.fit_degree or 2))
            h_now = eval_fit(fit, q_si)
            if not h_now or h_now <= 0:
                return None
            ratio = (target / h_now) ** 0.5
            # Store the cut in inches so the rework dialog can prefill
            st = (self.session.raw_meta or {}).get("shoptech") or {}
            try:
                d0 = float(st.get("UPPER IMPELLER DIA 1") or 0)
            except (TypeError, ValueError):
                d0 = 0.0
            if d0 > 0:
                self._trim_cut = max(0.0, d0 * (1.0 - ratio))
            return ratio
        cut = self._trim_cut
        if cut <= 0:
            return None
        st = (self.session.raw_meta or {}).get("shoptech") or {}
        try:
            d0 = float(st.get("UPPER IMPELLER DIA 1") or 0)
        except (TypeError, ValueError):
            d0 = 0.0
        if d0 <= 0:
            d0 = 10.0
        if mode == "conical":
            cut = (cut + self._trim_cut2) / 2.0
        return max(0.5, (d0 - cut) / d0)

    def _draw_predicted_trim(self, fits) -> None:
        ratio = self._trim_ratio()
        if ratio is None or abs(ratio - 1.0) < 1e-4:
            return
        hf = fits.get("H")
        pf = fits.get("P")
        ef = fits.get("eta")
        pen = pg.mkPen("#1F4E9C", width=1.6, style=Qt.DashLine)
        q_unit = self.q_unit.currentText()
        # Affinity: Q∝D, H∝D², P∝D³, η unchanged
        def overlay(plot, fit, yscale, ylabel):
            if fit is None:
                return
            qd = [from_si_flow(float(v) * ratio, q_unit) for v in fit.q_grid]
            if "Head" in ylabel:
                yd = [self._head_display(float(v) * yscale) for v in fit.y_grid]
            elif "Power" in ylabel:
                yd = [from_si_power(float(v) * yscale, self.p_unit.currentText()) for v in fit.y_grid]
            else:
                yd = [float(v) * 100.0 for v in fit.y_grid]
            plot.plot(qd, yd, pen=pen)
        overlay(self.h_plot, hf, ratio ** 2, "Head")
        overlay(self.p_plot, pf, ratio ** 3, "Power")
        overlay(self.e_plot, ef, 1.0, "Efficiency")

    def _draw_hi_target(self) -> None:
        """Dashed red HI 14.6 tolerance cross the curve must meet."""
        stand = self.session.stand
        if not stand.rated_flow or not stand.rated_head:
            return
        # Convert the ShopTech rated point into the currently selected display units
        qg_si = to_si_flow(stand.rated_flow, stand.rated_flow_unit)
        hg_si = to_si_length(stand.rated_head, stand.rated_head_unit)
        qg = from_si_flow(qg_si, self.q_unit.currentText())
        hg = self._head_display(hg_si)
        grade = (stand.acceptance_grade or "2B").upper()
        tol = ACCEPTANCE_TOLERANCE.get(grade, ACCEPTANCE_TOLERANCE["2B"])
        tq = tol["Q"]
        th = tol["H"]
        q_lo = qg * (1.0 + (tq[0] or 0.0) / 100.0) if tq[0] is not None else qg
        q_hi = qg * (1.0 + (tq[1] or 0.0) / 100.0) if tq[1] is not None else qg
        h_lo = hg * (1.0 + (th[0] or 0.0) / 100.0) if th[0] is not None else hg
        h_hi = hg * (1.0 + (th[1] or 0.0) / 100.0) if th[1] is not None else hg
        pen = pg.mkPen(RED, width=2.0, style=Qt.DashLine)
        # Tolerance cross only: horizontal Q arm at HG, vertical H arm at QG
        self.h_plot.plot([q_lo, q_hi], [hg, hg], pen=pen)
        self.h_plot.plot([qg, qg], [h_lo, h_hi], pen=pen)
        # Power not-to-exceed line when a maximum is set
        if self._power_g > 0:
            from ..units import to_si_power, from_si_power
            p_limit = from_si_power(to_si_power(self._power_g, "hp"), self.p_unit.currentText())
            self.p_plot.addItem(pg.InfiniteLine(
                pos=p_limit, angle=0,
                pen=pg.mkPen(RED, width=1.5, style=Qt.DashLine),
                label=f"Max {self._power_g:.1f} hp",
            ))

    def _update_flags(self, fits) -> None:
        """Shutoff stability, speed drift, and missing-point gap warnings."""
        bits = []
        hf = fits.get("H")
        if hf is not None and hf.q_grid.size > 2:
            # Shutoff stability: head should fall as flow rises near zero
            q0, h0 = float(hf.q_grid[0]), float(hf.y_grid[0])
            q1, h1 = float(hf.q_grid[1]), float(hf.y_grid[1])
            if q1 > q0 and h1 >= h0 * 0.995:
                bits.append("Shutoff: head flat or rising — check stability")
        # Speed drift across accepted points
        speeds = [p.reduced.n_rpm for p in self.session.points
                  if p.reduced.include_in_curve and p.reduced.n_rpm]
        if len(speeds) >= 2:
            drift = (max(speeds) - min(speeds)) / (sum(speeds) / len(speeds)) * 100
            if drift > 1.0:
                bits.append(f"Speed drift {drift:.1f}% across accepted points")
        # Missing-point gap around rated flow
        qs = sorted(p.reduced.q_m3s for p in self.session.points
                    if p.reduced.include_in_curve and p.reduced.q_m3s)
        if self.session.stand.rated_flow and len(qs) >= 2:
            from ..units import to_si_flow
            qg = to_si_flow(self.session.stand.rated_flow, self.session.stand.rated_flow_unit)
            gaps = [qs[i+1] - qs[i] for i in range(len(qs)-1)]
            if gaps and max(gaps) > 0.25 * qg:
                bits.append("Large flow gap in accepted points — fit may be weak near rated")
        self.flags.setText("  ·  ".join(bits))

    def _update_verdict(self, fits) -> None:
        g = check_guarantee(self.session, fits)
        bits = []
        for label, val in (("H at QG", g.h_pass), ("Q at HG", g.q_pass), ("Power", g.p_pass), ("η", g.eta_pass)):
            if val is None:
                bits.append(f"{label}: n/a")
            else:
                bits.append(f"{label}: {'PASS' if val else 'FAIL'}")
        known = [v for v in (g.h_pass, g.q_pass) if v is not None]
        # HI 14.6: the curve meets the grade if it crosses either the head
        # tolerance line or the flow tolerance line. Either one is enough.
        hi_ok = any(known) if known else None

        # NFPA 20, only when the points are shown: shutoff must be below
        # 140% of rated, carryout (150%) must be at or above 65% of rated.
        nfpa_ok = None
        if self.nfpa.isChecked():
            checks = nfpa_points(self.session, fits)
            by_name = {c.name: c for c in checks}
            so = by_name.get("Shutoff")
            co = by_name.get("Overload 150%")
            so_ok = so.passed if so is not None else None
            co_ok = co.passed if co is not None else None
            if so is not None:
                bits.append(f"NFPA shutoff ≤140%: {'PASS' if so_ok else 'FAIL'}")
            if co is not None:
                bits.append(f"NFPA carryout ≥65%: {'PASS' if co_ok else 'FAIL'}")
            if so_ok is None and co_ok is None:
                nfpa_ok = None
            else:
                nfpa_ok = (so_ok is not False) and (co_ok is not False) and (so_ok or co_ok)

        # Optional efficiency minimum and power not-to-exceed
        if self._eta_g > 0:
            e_at = eval_fit(fits.get("eta"), to_si_flow(
                self.session.stand.rated_flow, self.session.stand.rated_flow_unit
            )) if self.session.stand.rated_flow else None
            if e_at is not None:
                ok = e_at * 100.0 >= self._eta_g
                bits.append(f"η ≥ {self._eta_g:.1f}%: {'PASS' if ok else 'FAIL'}")
                if not ok:
                    hi_ok = False
        if self._power_g > 0:
            p_at = eval_fit(fits.get("P"), to_si_flow(
                self.session.stand.rated_flow, self.session.stand.rated_flow_unit
            )) if self.session.stand.rated_flow else None
            if p_at is not None:
                from ..units import from_si_power
                p_hp = from_si_power(p_at, "hp")
                ok = p_hp <= self._power_g
                bits.append(f"Power ≤ {self._power_g:.1f} hp: {'PASS' if ok else 'FAIL'}")
                if not ok:
                    hi_ok = False

        label = "MEETS HI 14.6" if not self.nfpa.isChecked() else "MEETS HI 14.6 + NFPA 20"
        fail_label = "DOES NOT MEET HI 14.6" if not self.nfpa.isChecked() else "DOES NOT MEET HI 14.6 + NFPA 20"
        if hi_ok is None and nfpa_ok is None:
            verdict, color = "INCOMPLETE", "#8A6A12"
            self._program_result = "INCOMPLETE"
        elif hi_ok is False or nfpa_ok is False:
            verdict, color = fail_label, RED
            self._program_result = "FAIL"
        else:
            verdict, color = label, "#1B7A3A"
            self._program_result = "MEETS"
        self._program_details = " · ".join(bits)
        bg = {"MEETS": "#DCEFE2", "FAIL": "#F4D0CC", "INCOMPLETE": "#F8E4C4"}[self._program_result]
        self.hi_verdict.setText(f"{verdict}   ·   Grade {g.grade}")
        self.hi_verdict.setStyleSheet(
            f"font-size:22px; font-weight:800; color:{color}; padding:10px 14px; "
            f"border-radius:8px; background:{bg}; letter-spacing:0.5px;"
        )
        # Secondary line keeps the detail so the engineer can still double-check
        if not hasattr(self, "hi_detail"):
            self.hi_detail = QLabel("")
            self.hi_detail.setAlignment(Qt.AlignCenter)
            self.hi_detail.setStyleSheet("font-size:13px; color:#4A5A68; padding:2px 0 6px 0;")
            # insert just after the verdict
            parent = self.hi_verdict.parentWidget()
            lay = parent.layout() if parent else None
            if lay is not None:
                lay.insertWidget(lay.indexOf(self.hi_verdict) + 1, self.hi_detail)
        self.hi_detail.setText(self._program_details)

    def _fill_keys(self, fits) -> None:
        stand = self.session.stand
        q_unit = self.q_unit.currentText()
        h_unit = self.h_unit.currentText()
        p_unit = self.p_unit.currentText()
        rows = []

        def add(name, q_si):
            if q_si is None:
                return
            h = eval_fit(fits.get("H"), q_si)
            p = eval_fit(fits.get("P"), q_si)
            e = eval_fit(fits.get("eta"), q_si)
            rows.append((
                name,
                from_si_flow(q_si, q_unit),
                self._head_display(h) if h is not None else None,
                from_si_power(p, p_unit) if p is not None else None,
                100.0 * e if e is not None else None,
                "",
            ))

        qg = None
        if stand.rated_flow:
            from ..units import to_si_flow
            qg = to_si_flow(stand.rated_flow, stand.rated_flow_unit)
        add("Shutoff", 0.0)
        add("Rated", qg)
        # BEP: max efficiency on the fit grid
        ef = fits.get("eta")
        if ef is not None and ef.y_grid.size:
            i = int(np.nanargmax(ef.y_grid))
            add("BEP", float(ef.q_grid[i]))
        if qg is not None:
            add("Carryout 150%", qg * 1.5)
        # Max flow in included data
        qs = [p.reduced.q_corr_m3s for p in self.session.points
              if p.reduced.include_in_curve and p.reduced.q_corr_m3s is not None]
        if qs:
            add("Max flow", max(qs))

        # NPSH3 if present
        npsh_note = ""
        if self.session.stand.test_type == "npsh":
            clusters = cluster_npsh(self.session)
            bits = []
            for c in clusters:
                if c.npsh3_display is not None:
                    bits.append(f"{c.flow_label}: {c.npsh3_display:.2f}")
            npsh_note = "; ".join(bits)

        self.keys.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                text = "" if val is None else (f"{val:.2f}" if isinstance(val, float) else str(val))
                if j == 5 and npsh_note and i == 0:
                    text = npsh_note
                self.keys.setItem(i, j, QTableWidgetItem(text))

    def _current_fits(self) -> dict:
        q, h, p, e = self._xy()
        degree = int(self.session.fit_degree or 2)
        def _finite(x, y):
            m = np.isfinite(x) & np.isfinite(y)
            return x[m], y[m]
        hq, pq, eq = _finite(q, h), _finite(q, p), _finite(q, e)
        return {
            "H": fit_poly(*hq, degree) if hq[0].size else None,
            "P": fit_poly(*pq, degree) if pq[0].size else None,
            "eta": fit_poly(*eq, degree) if eq[0].size else None,
        }

    def _stamp(self) -> None:
        stamp = self.stamp.currentText()
        program = getattr(self, "_program_result", "")
        program_overridden = program == "FAIL" and stamp == "PASS"
        rework = []
        rework_note = ""
        # Non-pass on a performance test opens the rework picker
        if stamp != "PASS":
            prefill = None
            if getattr(self, "_trim_mode", "none") != "none":
                prefill = {
                    "mode": self._trim_mode,
                    "cut": getattr(self, "_trim_cut", 0.0),
                    "cut2": getattr(self, "_trim_cut2", 0.0),
                }
            dlg = ReworkDialog(self, program, getattr(self, "_program_details", ""), prefill=prefill)
            if dlg.exec() != QDialog.Accepted:
                return
            rework = dlg.selected()
            rework_note = dlg.note_text()
        from PySide6.QtWidgets import QInputDialog
        initials, ok = QInputDialog.getText(self, "Stamp", "Your initials:")
        if not ok:
            return
        initials = initials.strip().upper()
        include_ds = False
        if stamp in ("PASS", "REVIEW", "CUSTOMER WITNESS"):
            ans = QMessageBox.question(
                self, "Datasheet",
                "Include a datasheet with the test points (raw and with losses)?",
                QMessageBox.Yes | QMessageBox.No,
            )
            include_ds = ans == QMessageBox.Yes
        default = f"pump_test_{stamp.lower().replace(' ', '_')}.pdf"
        path, _ = QFileDialog.getSaveFileName(self, "Save customer PDF", default, "PDF (*.pdf)")
        if not path:
            return
        try:
            # Hand the Step 4 curves to the report so the print matches the screen
            self.session.display_rpm = float(self.rpm.value()) if self.speed.currentData() == "rated" else None
            self.session.nfpa20 = self.nfpa.isChecked()
            self.session.step4_fits = {
                k: {"q": list(f.q_grid), "y": list(f.y_grid)}
                for k, f in self._current_fits().items() if f is not None
            }
            write_report(self.session, path, include_datasheets=include_ds, include_calcs=False, stamp=stamp, initials=initials)
            log = append_stamp(
                self.session,
                stamp,
                note=rework_note,
                pdf_path=path,
                program_result=program,
                program_details=getattr(self, "_program_details", ""),
                program_overridden=program_overridden,
            )
            if rework or rework_note:
                self._append_rework(log, rework, rework_note)
                rework_path = Path(path).with_name(Path(path).stem + "_rework.pdf")
                write_rework_form(
                    self.session, rework_path, rework, rework_note,
                    program, getattr(self, "_program_details", ""),
                )
            else:
                rework_path = None
            flag = "  ·  PROGRAM OVERRIDDEN" if program_overridden else ""
            rework_txt = f"\nRework form: {rework_path}" if rework_path else ""
            QMessageBox.information(
                self,
                "Stamped",
                f"Stamp {stamp}{flag}\nwritten to log\n{log}\nand PDF\n{path}{rework_txt}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Stamp failed", str(exc))

    def _append_rework(self, log_path, rework: list[str], note: str) -> None:
        """Add rework fields to the most recent log line."""
        import json
        from pathlib import Path
        path = Path(log_path)
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines:
            return
        row = json.loads(lines[-1])
        row["rework"] = rework
        row["rework_note"] = note
        lines[-1] = json.dumps(row)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
