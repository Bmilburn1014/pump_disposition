"""Local desktop GUI for pump test-curve disposition."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QSplitter,
    QTextBrowser,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..curve import check_guarantee, fit_label, fit_session
from ..nfpa20 import nfpa_points
from ..mechanical import assess_mechanical, vibration_fft
from ..npsh import cluster_npsh
from ..demo_data import make_demo_session
from ..export_xlsx import export_workbook
from ..report import write_report
from ..review import format_review, review_session
from .curve_window import CurveWindow
from .mech_window import MechWindow
from .npsh_window import NpshWindow
from ..hi_tables import fluctuation_limit_pct
from ..hydraulics import display_row, reduce_session
from ..ingest import load_session, load_stand
from ..models import TestSession
from ..pipeline import analyze
from ..units import from_si_flow, from_si_length, from_si_power
from ..waveform import assess_session

pg.setConfigOptions(antialias=True, background="#F7F9FB", foreground="#1B2A3A")

NAVY = "#16324F"
TEAL = "#1F6F73"
PLUM = "#5B3A6E"
AMBER = "#C47B16"
RED = "#B42318"
INK = "#1B2A3A"

SEVERITY_COLOR = {
    "ok": QColor("#DCEFE2"),
    "info": QColor("#DCEFE2"),
    "warn": QColor("#F8E4C4"),
    "fail": QColor("#F4D0CC"),
}

WAVE_ORDER = [
    "flow",
    "suction_pressure",
    "discharge_pressure",
    "power",
    "speed",
    "torque",
    "temperature",
    "first_stage_head",
    "tdh_daq",
    "valve",
    "vibration",
    "vib_x",
    "vib_y",
    "vib_z",
    "bearing_temp",
    "casing_temp",
    "ambient_temp",
    "liquid_level",
]

APP_QSS = """
QMainWindow, QWidget { background: #F3F5F7; color: #1A2330; font-family: "Segoe UI", "Inter", "Calibri", sans-serif; font-size: 13px; }
QMenuBar { background: #FFFFFF; color: #1A2330; padding: 4px 10px; border-bottom: 1px solid #E4E9EE; }
QMenuBar::item { padding: 5px 10px; border-radius: 6px; }
QMenuBar::item:selected { background: #EEF3F5; }
QMenu { background: #FFFFFF; color: #1A2330; border: 1px solid #E4E9EE; }
QStatusBar { background: #FFFFFF; color: #5B6B7A; font-size: 12px; border-top: 1px solid #E4E9EE; }
QFrame#card { background: #FFFFFF; border: 1px solid #E4E9EE; border-radius: 12px; }
QFrame#header { background: #FFFFFF; border: none; border-bottom: 1px solid #E4E9EE; }
QLabel#brand { color: #102033; font-size: 18px; font-weight: 700; }
QLabel#subtitle { color: #6B7C8A; font-size: 12px; }
QLabel#section { color: #6B7C8A; font-size: 11px; font-weight: 700; letter-spacing: 0.8px; }
QLabel#metricName { color: #6B7C8A; font-size: 11px; font-weight: 600; }
QLabel#metricValue { color: #102033; font-size: 20px; font-weight: 700; }
QLabel#caption { color: #102033; font-size: 13px; font-weight: 600; }
QLabel#fitEq { color: #6B7C8A; font-size: 11px; }
QComboBox, QPlainTextEdit, QLineEdit {
    background: #F8FAFB; border: 1px solid #E4E9EE; border-radius: 8px; padding: 5px 8px;
}
QComboBox:focus, QPlainTextEdit:focus { border: 1px solid #2A9B9F; }
QPushButton {
    background: #1F7A7E; color: white; border: none; border-radius: 8px;
    padding: 8px 14px; font-weight: 600;
}
QPushButton:hover { background: #186568; }
QPushButton#ghost { background: #FFFFFF; color: #1A2330; border: 1px solid #E4E9EE; }
QCheckBox { spacing: 8px; color: #1A2330; }
QTableWidget, QTreeWidget {
    background: #FFFFFF; border: none; outline: none;
    selection-background-color: #E7F4F4; selection-color: #102033;
    alternate-background-color: #F8FAFB; gridline-color: #EEF2F5;
    show-decoration-selected: 1;
}
QTableWidget::item, QTreeWidget::item { padding: 4px 6px; }
QTableWidget::item:selected, QTreeWidget::item:selected {
    background: #E7F4F4; color: #102033;
}
QTableWidget::item:hover, QTreeWidget::item:hover { background: #F0F4F6; }
QHeaderView::section {
    background: #F8FAFB; color: #5B6B7A; border: none;
    border-bottom: 1px solid #E4E9EE; padding: 7px 8px; font-weight: 600;
}
QScrollBar:vertical { background: transparent; width: 8px; }
QScrollBar::handle:vertical { background: #C9D3DB; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""

HYDRAULICS_HELP = """
<h2>What the tool computes</h2>
<p>All internal math is SI. Display units are converted at the edge.</p>
<h3>1. Point averages</h3>
<p>Each captured channel is the mean of the finite samples in the waveform
(typically 5 s at 100 Hz). Pressure, flow, power and speed are converted with
the channel unit string from the TDMS.</p>
<h3>2. Gauge vs absolute</h3>
<p>If the suction channel is tagged <b>gauge</b> (default on this stand),
barometric pressure is added before NPSHA. Absolute transducers are used as-is.
Discharge used in TDH is a difference, so gauge vs absolute cancels if both
taps are the same type.</p>
<h3>3. Velocity head</h3>
<p>v = Q / A at the tap diameter. Velocity head = v² / 2g.</p>
<h3>4. Darcy–Weisbach losses (not Hazen–Williams)</h3>
<p>Major: h<sub>f</sub> = f (L/D) v² / 2g, with f from Swamee–Jain when roughness
is given, otherwise the stand Darcy f.</p>
<p>Minor: h<sub>m</sub> = K v² / 2g. Sudden expansion K = (1 − (d/D)²)².
Sudden contraction K = 0.5 (1 − β²). Gradual reducer/expander scales that K
by included angle.</p>
<p>Geometry comes from ShopTech (column, adaptor, tap-to-flange) when those
fields are non-zero, else from the stand YAML.</p>
<h3>5. Total head (HI 14.6 flange / bowl)</h3>
<p>Closed suction (end suction, inline, split case, canned VT with a suction tap):</p>
<p><code>H = (h<sub>d</sub> + h<sub>Jd</sub>) − (h<sub>s</sub> − h<sub>Js</sub>)</code></p>
<p>where h = p/(ρg) + z + v²/2g at each tap, and h<sub>J</sub> is the Darcy path
from that tap to the HI reference plane (flange or bowl).</p>
<p>Open-suction vertical turbine (no suction tap, water surface is the inlet):</p>
<p><code>H = h<sub>d</sub> + h<sub>Jd</sub> + h<sub>Js</sub></code></p>
<h3>6. NPSHA</h3>
<p><code>NPSHA = p<sub>s,abs</sub>/(ρg) + z<sub>s</sub> + v<sub>s</sub>²/2g − p<sub>v</sub>/(ρg)</code></p>
<p>On vertical turbines the suction-path loss is subtracted so NPSHA is at the
first-stage eye. Vapor pressure is ShopTech if present, else Tetens at the
measured (or design) temperature.</p>
<h3>7. Power and efficiency</h3>
<p>Hydraulic power = ρ g Q H. Pump efficiency = P<sub>hyd</sub> / P<sub>shaft</sub>.
If only torque and speed exist, P = Tω.</p>
<h3>8. Speed correction</h3>
<p>When a tach channel exists: Q ∝ n, H ∝ n², P ∝ n³ to rated speed.
This TDMS currently has no speed channel, so no affinity is applied.</p>
<h3>9. NPSH3</h3>
<p>Points are grouped by flow. H0 is the mean head of the highest-NPSHA third.
NPSH3 is interpolated where head crosses 0.97 H0. Multistage units use
first-stage head when that channel exists.</p>
<h3>10. NFPA 20 (optional overlay)</h3>
<p>Shutoff ≤ 140% rated head; 100% Q ≥ rated head; 150% Q ≥ 65% rated head.
Evaluated on the fitted H–Q curve.</p>
<p><i>Not yet in the reduction:</i> packing / mechanical-seal power correction,
viscosity correction (HI 9.6.7), and bowl-vs-pump column loss split beyond what
ShopTech already supplies as K and length.</p>
"""


def _card() -> QFrame:
    f = QFrame()
    f.setObjectName("card")
    return f


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Pump Curve Disposition")
        self.resize(1680, 980)
        self.session: TestSession | None = None
        self._selected = 0
        self._selected_cluster = 0
        self._npsh_clusters = []
        self._build()
        self._load_demo(silent=True)

    def _build(self) -> None:
        open_act = QAction("Open DAQ file…", self)
        open_act.triggered.connect(self.open_file)
        stand_act = QAction("Load stand config…", self)
        stand_act.triggered.connect(self.open_stand)
        demo_act = QAction("Load demo performance test", self)
        demo_act.triggered.connect(lambda: self._load_demo(silent=False))
        npsh_act = QAction("Load demo NPSH test", self)
        npsh_act.triggered.connect(self._load_npsh_demo)
        mech_act = QAction("Load demo mechanical run", self)
        mech_act.triggered.connect(self._load_mech_demo)
        export_act = QAction("Export Excel report…", self)
        export_act.triggered.connect(self.export_xlsx)
        print_act = QAction("Print test report…", self)
        print_act.triggered.connect(self.print_report)
        review_act = QAction("Review ShopTech / waveforms…", self)
        review_act.triggered.connect(self.show_review)
        quit_act = QAction("Quit", self)
        quit_act.triggered.connect(self.close)
        file_menu = self.menuBar().addMenu("&File")
        for a in (open_act, stand_act, demo_act, npsh_act, mech_act, print_act, review_act, export_act, quit_act):
            file_menu.addAction(a)
        help_menu = self.menuBar().addMenu("&Help")
        hyd_act = QAction("Hydraulic calculation basis…", self)
        hyd_act.triggered.connect(self._show_hydraulics_help)
        help_menu.addAction(hyd_act)

        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(64)
        hbox = QHBoxLayout(header)
        hbox.setContentsMargins(18, 8, 18, 8)
        brand_col = QVBoxLayout()
        brand = QLabel("Pump Curve Disposition")
        brand.setObjectName("brand")
        sub = QLabel("HI 14.6  ·  waveform QA  ·  Darcy head  ·  customer curve")
        sub.setObjectName("subtitle")
        self.brand_sub = sub
        brand_col.addWidget(brand)
        brand_col.addWidget(sub)
        hbox.addLayout(brand_col)
        hbox.addStretch(1)
        self.header_meta = QLabel("No test loaded")
        self.header_meta.setObjectName("subtitle")
        self.header_meta.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        hbox.addWidget(self.header_meta)
        self.confirm_btn = QPushButton("Confirm ShopTech / data valid")
        self.confirm_btn.setObjectName("primary")
        self.confirm_btn.clicked.connect(self._open_curve)
        hbox.addWidget(self.confirm_btn)

        # --- left: points ---
        self.point_table = QTableWidget(0, 8)
        self.point_table.setHorizontalHeaderLabels(
            ["Point", "Q", "H", "P", "η %", "Valid", "In curve", "Flags"]
        )
        self.point_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.point_table.setSelectionMode(QTableWidget.SingleSelection)
        self.point_table.setAlternatingRowColors(True)
        self.point_table.verticalHeader().setVisible(False)
        self.point_table.setShowGrid(False)
        self.point_table.verticalHeader().setDefaultSectionSize(28)
        self.point_table.cellClicked.connect(self._on_point_clicked)
        self.point_table.horizontalHeader().setStretchLastSection(True)

        self.guarantee_label = QLabel("Guarantee —")
        self.guarantee_label.setObjectName("caption")
        self.guarantee_label.setWordWrap(True)
        export_btn = QPushButton("Export customer workbook")
        export_btn.clicked.connect(self.export_xlsx)

        left_card = _card()
        left_l = QVBoxLayout(left_card)
        left_l.setContentsMargins(12, 12, 12, 12)
        sec = QLabel("TEST POINTS")
        sec.setObjectName("section")
        self.left_sec = sec
        self.point_tree = QTreeWidget()
        self.point_tree.setColumnCount(4)
        self.point_tree.setHeaderLabels(["Flow / point", "NPSH3 / H", "NPSHA", "Flags"])
        self.point_tree.setAlternatingRowColors(True)
        self.point_tree.setRootIsDecorated(True)
        self.point_tree.setUniformRowHeights(True)
        self.point_tree.itemClicked.connect(self._on_tree_clicked)
        self.point_tree.header().setStretchLastSection(True)
        self.left_stack = QStackedWidget()
        self.left_stack.addWidget(self.point_table)
        self.left_stack.addWidget(self.point_tree)
        left_l.addWidget(sec)
        left_l.addWidget(self.left_stack, 1)
        left_l.addWidget(self.guarantee_label)
        left_l.addWidget(export_btn)

        # --- center: curves + waveforms ---
        tool = QFrame()
        tool.setObjectName("card")
        tool_l = QHBoxLayout(tool)
        tool_l.setContentsMargins(12, 8, 12, 8)
        fit_lbl = QLabel("CURVE FIT")
        fit_lbl.setObjectName("section")
        self.fit_lbl = fit_lbl
        self.degree_box = QComboBox()
        self.degree_box.addItem("1  ·  Linear", 1)
        self.degree_box.addItem("2  ·  Quadratic  (typical HI shop fit)", 2)
        self.degree_box.addItem("3  ·  Cubic", 3)
        self.degree_box.addItem("4  ·  Quartic", 4)
        self.degree_box.setCurrentIndex(1)
        self.degree_box.setMinimumWidth(260)
        self.degree_box.currentIndexChanged.connect(self._change_degree)
        grade_lbl = QLabel("ACCEPTANCE")
        grade_lbl.setObjectName("section")
        self.grade_box = QComboBox()
        self.grade_box.addItems(["1B", "1E", "1U", "2B", "2U", "3B"])
        self.grade_box.currentTextChanged.connect(self._change_grade)
        self.fit_hint = QLabel("Changing the degree refits H, P and η and re-checks the guarantee.")
        self.fit_hint.setObjectName("fitEq")
        self.npsh_hint = QLabel("Suction-throttle NPSH3  ·  head vs NPSHA by flow  ·  3% drop")
        self.npsh_hint.setObjectName("fitEq")
        self.npsh_hint.hide()
        tool_l.addWidget(fit_lbl)
        tool_l.addWidget(self.degree_box)
        tool_l.addSpacing(18)
        tool_l.addWidget(grade_lbl)
        tool_l.addWidget(self.grade_box)
        tool_l.addSpacing(12)
        self.nfpa_box = QCheckBox("NFPA 20 points")
        self.nfpa_box.setToolTip("Shutoff ≤ 140% rated · 100% Q ≥ rated head · 150% Q ≥ 65% rated head")
        self.nfpa_box.stateChanged.connect(self._toggle_nfpa)
        tool_l.addWidget(self.fit_hint, 1)
        tool_l.addWidget(self.npsh_hint, 1)
        tool_l.addWidget(self.nfpa_box)

        self.h_plot = pg.PlotWidget()
        self.p_plot = pg.PlotWidget()
        self.e_plot = pg.PlotWidget()
        self.h_eq = QLabel("H")
        self.p_eq = QLabel("P")
        self.e_eq = QLabel("η")
        for lab in (self.h_eq, self.p_eq, self.e_eq):
            lab.setObjectName("fitEq")
            lab.setWordWrap(True)
        curve_row = QWidget()
        curve_l = QHBoxLayout(curve_row)
        curve_l.setContentsMargins(0, 0, 0, 0)
        curve_l.setSpacing(8)
        self.h_card = self.p_card = self.e_card = None
        cards = []
        for plt, title, eq in (
            (self.h_plot, "Head vs flow", self.h_eq),
            (self.p_plot, "Power vs flow", self.p_eq),
            (self.e_plot, "Efficiency vs flow", self.e_eq),
        ):
            plt.setBackground("#F7F9FB")
            plt.showGrid(x=True, y=True, alpha=0.25)
            plt.setTitle(title, color=NAVY, size="12pt")
            plt.addLegend(offset=(6, 6))
            plt.getAxis("left").setTextPen(INK)
            plt.getAxis("bottom").setTextPen(INK)
            wrap = QFrame()
            wrap.setObjectName("card")
            inner = QVBoxLayout(wrap)
            inner.setContentsMargins(6, 6, 6, 6)
            inner.addWidget(plt, 1)
            inner.addWidget(eq)
            curve_l.addWidget(wrap, 1)
            cards.append(wrap)
        self.h_card, self.p_card, self.e_card = cards

        self.wave_plot = pg.GraphicsLayoutWidget()
        self.wave_plot.setBackground("#F7F9FB")
        wave_wrap = _card()
        self.wave_wrap = wave_wrap
        wave_l = QVBoxLayout(wave_wrap)
        wave_l.setContentsMargins(10, 8, 10, 8)
        self.wave_caption = QLabel("Waveforms")
        self.wave_caption.setObjectName("caption")
        wave_l.addWidget(self.wave_caption)
        wave_l.addWidget(self.wave_plot, 1)

        center = QWidget()
        center_l = QVBoxLayout(center)
        center_l.setContentsMargins(0, 0, 0, 0)
        center_l.setSpacing(8)
        center_l.addWidget(tool)
        plots = QSplitter(Qt.Vertical)
        plots.addWidget(curve_row)
        plots.addWidget(wave_wrap)
        plots.setSizes([420, 360])
        center_l.addWidget(plots, 1)

        # --- right: selected point ---
        right = _card()
        right_l = QVBoxLayout(right)
        right_l.setContentsMargins(14, 12, 14, 12)
        rs = QLabel("SELECTED POINT")
        rs.setObjectName("section")
        right_l.addWidget(rs)
        self.sel_name = QLabel("—")
        self.sel_name.setObjectName("caption")
        right_l.addWidget(self.sel_name)

        metrics = QFrame()
        mg = QHBoxLayout(metrics)
        mg.setContentsMargins(0, 6, 0, 8)
        self.m_q, self.m_h, self.m_p, self.m_e = (self._metric("FLOW"), self._metric("HEAD"),
                                                  self._metric("POWER"), self._metric("EFF"))
        for w in (self.m_q, self.m_h, self.m_p, self.m_e):
            mg.addWidget(w)
        right_l.addWidget(metrics)

        ov = QLabel("DISPOSITION")
        ov.setObjectName("section")
        right_l.addWidget(ov)
        self.user_valid = QComboBox()
        self.user_valid.addItems(["Auto (use waveform QA)", "Force valid", "Force invalid"])
        self.user_valid.currentIndexChanged.connect(self._apply_override)
        right_l.addWidget(self.user_valid)
        self.include_box = QCheckBox("Include in published curve")
        self.include_box.stateChanged.connect(self._apply_override)
        right_l.addWidget(self.include_box)
        self.intent_box = QCheckBox("Customer intent met (engineer sign-off)")
        self.intent_box.stateChanged.connect(self._apply_intent)
        self.intent_box.hide()
        right_l.addWidget(self.intent_box)

        fl = QLabel("FLAGS")
        fl.setObjectName("section")
        right_l.addWidget(fl)
        self.flag_view = QPlainTextEdit()
        self.flag_view.setReadOnly(True)
        self.flag_view.setMaximumHeight(140)
        right_l.addWidget(self.flag_view)

        nl = QLabel("NOTE")
        nl.setObjectName("section")
        right_l.addWidget(nl)
        self.note_edit = QPlainTextEdit()
        self.note_edit.setPlaceholderText("Why this point is in or out of the curve…")
        self.note_edit.setMaximumHeight(90)
        self.note_edit.textChanged.connect(self._apply_note)
        right_l.addWidget(self.note_edit)

        ml = QLabel("POINT METADATA")
        ml.setObjectName("section")
        right_l.addWidget(ml)
        self.meta_view = QPlainTextEdit()
        self.meta_view.setReadOnly(True)
        right_l.addWidget(self.meta_view, 1)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(left_card)
        split.addWidget(center)
        split.addWidget(right)
        split.setSizes([310, 1040, 300])

        root = QWidget()
        root_l = QVBoxLayout(root)
        root_l.setContentsMargins(0, 0, 0, 0)
        root_l.setSpacing(8)
        root_l.addWidget(header)
        body = QWidget()
        body_l = QVBoxLayout(body)
        body_l.setContentsMargins(10, 0, 10, 10)
        body_l.addWidget(split)
        root_l.addWidget(body, 1)
        self.setCentralWidget(root)
        self.statusBar().showMessage("Open a TDMS session or load the demo test")

    def _metric(self, name: str) -> QWidget:
        w = QWidget()
        l = QVBoxLayout(w)
        l.setContentsMargins(0, 0, 6, 0)
        n = QLabel(name)
        n.setObjectName("metricName")
        v = QLabel("—")
        v.setObjectName("metricValue")
        l.addWidget(n)
        l.addWidget(v)
        w.value_label = v  # type: ignore[attr-defined]
        w.name_label = n  # type: ignore[attr-defined]
        return w

    def _is_npsh(self) -> bool:
        return bool(self.session and self.session.stand.test_type == "npsh")

    def _is_mech(self) -> bool:
        return bool(self.session and self.session.stand.test_type == "mechanical_run")

    def _apply_mode_chrome(self) -> None:
        npsh = self._is_npsh()
        mech = self._is_mech()
        special = npsh or mech
        self.degree_box.setVisible(not special)
        self.fit_lbl.setVisible(not special)
        self.fit_hint.setVisible(not special)
        self.npsh_hint.setVisible(special)
        self.left_stack.setCurrentIndex(1 if special else 0)
        self.e_card.setVisible(not special)
        self.wave_wrap.setVisible(not mech)
        if mech:
            self.left_sec.setText("STATIONS")
        elif npsh:
            self.left_sec.setText("NPSH3 BY FLOW")
        else:
            self.left_sec.setText("TEST POINTS")
        if mech:
            self.brand_sub.setText("HI 14.6 mechanical run  ·  HI 9.6.4 vibration  ·  bearing temperature")
            self.include_box.setText("Count this sample toward the station hold")
            self.npsh_hint.setText("Standard hold is rated flow. 80% / 120% appear only when the contract paid for them.")
            self.m_q.name_label.setText("FLOW")
            self.m_h.name_label.setText("HOLD min")
            self.m_p.name_label.setText("VIB rms")
            self.m_e.name_label.setText("BRG °F")
            self.h_plot.setTitle("X Y Z waveform  ·  selected snapshot", color=NAVY, size="12pt")
            self.p_plot.setTitle("X Y Z spectrum  ·  selected snapshot", color=NAVY, size="12pt")
        elif npsh:
            self.brand_sub.setText("HI 14.6  ·  NPSH3 suction throttle  ·  3% head drop")
            self.include_box.setText("Include this throttle step in NPSH3")
            self.npsh_hint.setText("Select a flow on the left. Head vs NPSHA shows only that family. Horizontal line is H0 minus 3%.")
            self.m_q.name_label.setText("FLOW")
            self.m_h.name_label.setText("HEAD")
            self.m_p.name_label.setText("NPSHA")
            self.m_e.name_label.setText("VALVE")
            self.p_plot.setTitle("NPSH3 vs flow", color=NAVY, size="12pt")
            self.h_plot.setTitle("Head vs NPSHA  ·  selected flow", color=NAVY, size="12pt")
        else:
            self.brand_sub.setText("HI 14.6  ·  waveform QA  ·  Darcy head  ·  customer curve")
            self.include_box.setText("Include in published curve")
            self.point_table.setHorizontalHeaderLabels(
                ["Point", "Q", "H", "P", "η %", "Valid", "In curve", "Flags"]
            )
            self.m_q.name_label.setText("FLOW")
            self.m_h.name_label.setText("HEAD")
            self.m_p.name_label.setText("POWER")
            self.m_e.name_label.setText("EFF")
            self.h_plot.setTitle("Head vs flow", color=NAVY, size="12pt")
            self.p_plot.setTitle("Power vs flow", color=NAVY, size="12pt")
            self.e_plot.setTitle("Efficiency vs flow", color=NAVY, size="12pt")

    def _load_demo(self, silent: bool = False) -> None:
        self.session = analyze(make_demo_session())
        self._refresh_all()
        extra = self._maybe_review()
        if not silent:
            self.statusBar().showMessage(f"Loaded synthetic performance demo{extra}")

    def _load_npsh_demo(self) -> None:
        candidates = [
            Path("/home/workdir/artifacts/TDMS_npsh_demo.tdms"),
            Path("/home/workdir/artifacts/pump_disposition/TDMS_npsh_demo.tdms"),
        ]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            try:
                from ..demo_npsh import write_npsh_tdms
                path = write_npsh_tdms(Path("/tmp/TDMS_npsh_demo.tdms"))
            except Exception as exc:
                QMessageBox.critical(self, "NPSH demo", str(exc))
                return
        try:
            self.session = analyze(load_session(path))
            self.session.stand.test_type = "npsh"
            self._refresh_all()
            extra = self._maybe_review()
            self.statusBar().showMessage(f"Loaded NPSH demo {path}{extra}")
        except Exception as exc:
            QMessageBox.critical(self, "Load failed", str(exc))

    def _load_mech_demo(self) -> None:
        from ..demo_mech import make_mech_session
        self.session = make_mech_session(stations=(1.0,), minutes=12.0, plant_fault=True)
        self._refresh_all()
        extra = self._maybe_review()
        self.statusBar().showMessage(f"Loaded mechanical-run demo (100% Q, planted late vib spike){extra}")

    def _open_curve(self) -> None:
        if self.session is None:
            QMessageBox.information(self, "Curve", "Open a test first.")
            return
        ttype = self.session.stand.test_type
        if ttype == "npsh":
            self.curve_win = NpshWindow(self.session, self)
        elif ttype == "mechanical_run":
            self.curve_win = MechWindow(self.session, self)
        else:
            self.curve_win = CurveWindow(self.session, self)
        self.curve_win.show()

    def show_review(self) -> None:
        if self.session is None:
            QMessageBox.information(self, "Review", "Open a test first.")
            return
        items = review_session(self.session)
        text = format_review(items)
        fails = sum(1 for it in items if it.severity == "fail")
        warns = sum(1 for it in items if it.severity == "warn")
        title = f"Input review — {fails} fail, {warns} warn"
        box = QMessageBox(self)
        box.setWindowTitle("ShopTech / waveform review")
        box.setText(title)
        box.setInformativeText(text)
        box.setIcon(QMessageBox.Warning if fails else QMessageBox.Information)
        box.exec()

    def _maybe_review(self) -> str:
        if self.session is None:
            return ""
        items = review_session(self.session)
        fails = sum(1 for it in items if it.severity == "fail")
        warns = sum(1 for it in items if it.severity == "warn")
        if fails or warns:
            return f" — {fails} fail / {warns} warn (File → Review)"
        return ""

    def open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open DAQ session",
            "",
            "DAQ files (*.tdms *.pkl *.pickle *.json *.npz *.yaml *.yml);;TDMS (*.tdms);;All files (*)",
        )
        if not path:
            return
        try:
            stand = self.session.stand if self.session else None
            self.session = analyze(load_session(path, stand=stand))
            self._refresh_all()
            extra = self._maybe_review()
            self.statusBar().showMessage(f"Loaded {path}{extra}")
        except Exception as exc:
            QMessageBox.critical(self, "Load failed", str(exc))

    def open_stand(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Stand config", "", "YAML (*.yaml *.yml)")
        if not path or self.session is None:
            if path:
                QMessageBox.information(self, "Stand", "Open a test file first, then apply a stand config.")
            return
        try:
            self.session.stand = load_stand(path)
            analyze(self.session)
            self._refresh_all()
            extra = self._maybe_review()
            self.statusBar().showMessage(f"Applied stand {path}{extra}")
        except Exception as exc:
            QMessageBox.critical(self, "Stand load failed", str(exc))

    def print_report(self) -> None:
        if self.session is None:
            QMessageBox.information(self, "Print", "Open a test first.")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Print test report")
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel("Always includes the customer curve / data sheet for this test type."))
        ds = QCheckBox("Include HI 14.6 datasheet (raw readings + reduced points)")
        calc = QCheckBox("Include hydraulic calculation sheets")
        ds.setChecked(False)
        calc.setChecked(False)
        lay.addWidget(ds)
        lay.addWidget(calc)
        row = QHBoxLayout()
        ok = QPushButton("Print")
        cancel = QPushButton("Cancel")
        ok.clicked.connect(dlg.accept)
        cancel.clicked.connect(dlg.reject)
        row.addWidget(ok)
        row.addWidget(cancel)
        lay.addLayout(row)
        if dlg.exec() != QDialog.Accepted:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save test report", "pump_test_report.pdf", "PDF (*.pdf)")
        if not path:
            return
        try:
            write_report(
                self.session,
                path,
                include_datasheets=ds.isChecked(),
                include_calcs=calc.isChecked(),
            )
            self.statusBar().showMessage(f"Wrote report {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Print failed", str(exc))

    def export_xlsx(self) -> None:
        if self.session is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export workbook", "pump_test.xlsx", "Excel (*.xlsx)")
        if not path:
            return
        try:
            g = check_guarantee(self.session)
            export_workbook(self.session, path, guarantee=g)
            self.statusBar().showMessage(f"Wrote {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def _header_text(self) -> str:
        if self.session is None:
            return "No test loaded"
        meta = self.session.raw_meta or {}
        model = meta.get("model") or self.session.stand.name
        ttype = self.session.stand.test_type.replace("_", " ")
        src = Path(self.session.source_path).name if self.session.source_path else "demo"
        return f"{model}   ·   {ttype}   ·   {src}"

    def _refresh_all(self) -> None:
        if self.session is None:
            return
        self.header_meta.setText(self._header_text())
        self._apply_mode_chrome()
        self.nfpa_box.blockSignals(True)
        self.nfpa_box.setChecked(bool(self.session.nfpa20))
        self.nfpa_box.blockSignals(False)
        self.nfpa_box.setVisible(not self._is_npsh() and not self._is_mech())
        self.intent_box.setVisible(self._is_mech())
        if self._is_mech():
            self.intent_box.blockSignals(True)
            self.intent_box.setChecked(bool(self.session.mech_intent_met))
            self.intent_box.blockSignals(False)
        self.grade_box.blockSignals(True)
        self.grade_box.setCurrentText(self.session.stand.acceptance_grade.upper())
        self.grade_box.blockSignals(False)
        self.degree_box.blockSignals(True)
        idx = self.degree_box.findData(int(self.session.fit_degree or 2))
        self.degree_box.setCurrentIndex(idx if idx >= 0 else 1)
        self.degree_box.blockSignals(False)
        self._fill_table()
        self._fill_tree()
        self._draw_curves()
        self._update_guarantee()
        if self.session.points:
            idx = min(self._selected, len(self.session.points) - 1)
            if self._is_npsh() or self._is_mech():
                self._select_tree_point(idx)
            else:
                self.point_table.selectRow(idx)
            self._show_point(idx)

    def _fill_table(self) -> None:
        assert self.session is not None
        self.point_table.setRowCount(len(self.session.points))
        for i, p in enumerate(self.session.points):
            row = display_row(p, self.session.stand)
            if self._is_npsh():
                npsha = row["NPSHA"]
                valve = p.reduced.valve_pct
                vals = [
                    p.point_id,
                    f"{row['Q']:.1f}" if row["Q"] is not None else "—",
                    f"{row['H']:.1f}" if row["H"] is not None else "—",
                    f"{npsha:.1f}" if npsha is not None else "—",
                    f"{valve:.1f}" if valve is not None else "—",
                    "yes" if p.validity.is_valid else "NO",
                    "yes" if p.reduced.include_in_curve else "no",
                    p.validity.worst if p.validity.flags else "ok",
                ]
            else:
                vals = [
                    p.point_id,
                    f"{row['Q']:.1f}" if row["Q"] is not None else "—",
                    f"{row['H']:.1f}" if row["H"] is not None else "—",
                    f"{row['P']:.2f}" if row["P"] is not None else "—",
                    f"{row['eta_pct']:.1f}" if row["eta_pct"] is not None else "—",
                    "yes" if p.validity.is_valid else "NO",
                    "yes" if p.reduced.include_in_curve else "no",
                    p.validity.worst if p.validity.flags else "ok",
                ]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setFlags(item.flags() ^ Qt.ItemIsEditable)
                item.setTextAlignment(Qt.AlignCenter if c else Qt.AlignLeft | Qt.AlignVCenter)
                if c == len(vals) - 1:
                    item.setBackground(SEVERITY_COLOR.get(p.validity.worst, SEVERITY_COLOR["ok"]))
                self.point_table.setItem(i, c, item)
        self.point_table.resizeColumnsToContents()

    def _fill_tree(self) -> None:
        self.point_tree.clear()
        if self.session is None:
            return
        if self._is_mech():
            self._fill_mech_tree()
            return
        if not self._is_npsh():
            return
        self.point_tree.setHeaderLabels(["Flow / point", "NPSH3 / H", "NPSHA", "Flags"])
        self._npsh_clusters = cluster_npsh(self.session)
        h_unit = self.session.stand.display_head_unit
        for ci, cl in enumerate(self._npsh_clusters):
            n3 = f"{cl.npsh3_display:.2f} {h_unit}" if cl.npsh3_display is not None else "no 3% yet"
            parent = QTreeWidgetItem([
                cl.flow_label,
                f"NPSH3 {n3}",
                f"H0 {cl.h0_display:.1f} {h_unit}" if cl.h0_display is not None else "",
                cl.notes or f"{cl.n_points} steps",
            ])
            parent.setData(0, Qt.UserRole, ("cluster", ci))
            parent.setExpanded(True)
            font = parent.font(0)
            font.setBold(True)
            parent.setFont(0, font)
            for npsha_m, head_m, pt in cl.samples or []:
                try:
                    idx = self.session.points.index(pt)
                except ValueError:
                    continue
                row = display_row(pt, self.session.stand)
                child = QTreeWidgetItem([
                    pt.point_id,
                    f"H {row['H']:.1f}" if row["H"] is not None else "H —",
                    f"{row['NPSHA']:.1f}" if row["NPSHA"] is not None else "—",
                    pt.validity.worst if pt.validity.flags else "ok",
                ])
                child.setData(0, Qt.UserRole, ("point", idx, ci))
                parent.addChild(child)
            self.point_tree.addTopLevelItem(parent)
        self.point_tree.resizeColumnToContents(0)
        self.point_tree.resizeColumnToContents(1)

    def _fill_mech_tree(self) -> None:
        self.point_tree.setHeaderLabels(["Station / sample", "Hold", "Vib / temp", "Result"])
        mech = assess_mechanical(self.session)
        self._mech = mech
        for si, stn in enumerate(mech.stations):
            hold = f"{stn.duration_s/60:.1f} min" if stn.duration_s else "—"
            bits = []
            if stn.max_vib_ips is not None:
                bits.append(f"{stn.max_vib_ips:.3f} in/s")
            if stn.max_temp_f is not None:
                bits.append(f"{stn.max_temp_f:.0f} °F")
            result = "PASS"
            if stn.n_points == 0:
                result = "missing"
            elif stn.vib_pass is False or stn.temp_pass is False:
                result = "FAIL"
            elif stn.vib_pass is None or stn.temp_pass is None:
                result = "sensors?"
            parent = QTreeWidgetItem([stn.label, hold, "  ·  ".join(bits), result])
            parent.setData(0, Qt.UserRole, ("station", si))
            font = parent.font(0)
            font.setBold(True)
            parent.setFont(0, font)
            parent.setExpanded(True)
            for idx in stn.point_indices:
                p = self.session.points[idx]
                child = QTreeWidgetItem([p.point_id, "", "", "ok" if not p.validity.flags else p.validity.worst])
                child.setData(0, Qt.UserRole, ("point", idx, si))
                parent.addChild(child)
            self.point_tree.addTopLevelItem(parent)
        self.point_tree.resizeColumnToContents(0)

    def _select_tree_point(self, idx: int) -> None:
        root = self.point_tree.invisibleRootItem()
        for i in range(root.childCount()):
            parent = root.child(i)
            for j in range(parent.childCount()):
                child = parent.child(j)
                data = child.data(0, Qt.UserRole)
                if data and data[0] == "point" and data[1] == idx:
                    self.point_tree.setCurrentItem(child)
                    return
            data = parent.data(0, Qt.UserRole)
            if data and data[0] == "cluster" and data[1] == self._selected_cluster:
                self.point_tree.setCurrentItem(parent)

    def _on_tree_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        data = item.data(0, Qt.UserRole)
        if not data:
            return
        if data[0] in {"cluster", "station"}:
            self._selected_cluster = int(data[1])
            if data[0] == "station":
                mech = getattr(self, "_mech", None)
                if mech and 0 <= self._selected_cluster < len(mech.stations):
                    idxs = mech.stations[self._selected_cluster].point_indices
                    if idxs:
                        self._selected = idxs[0]
                self._draw_curves()
                self._update_guarantee()
                if self.session and self.session.points:
                    self._show_point(self._selected)
                return
            cl = self._npsh_clusters[self._selected_cluster] if self._npsh_clusters else None
            if cl and cl.samples:
                try:
                    self._selected = self.session.points.index(cl.samples[0][2])
                except Exception:
                    pass
            self._draw_curves()
            self._update_guarantee()
            if self.session and self.session.points:
                self._show_point(self._selected)
            return
        if data[0] == "point":
            self._selected = int(data[1])
            if len(data) > 2:
                self._selected_cluster = int(data[2])
            self._show_point(self._selected)

    def _on_point_clicked(self, row: int, _col: int) -> None:
        self._show_point(row)

    def _set_metric(self, widget: QWidget, value, unit: str) -> None:
        if value is None:
            widget.value_label.setText("—")
        elif isinstance(value, float):
            widget.value_label.setText(f"{value:.1f}\n{unit}" if unit else f"{value:.1f}")
        else:
            widget.value_label.setText(str(value))

    def _show_point(self, idx: int) -> None:
        if self.session is None or idx >= len(self.session.points):
            return
        self._selected = idx
        p = self.session.points[idx]
        self.user_valid.blockSignals(True)
        self.include_box.blockSignals(True)
        if p.validity.user_valid is True:
            self.user_valid.setCurrentIndex(1)
        elif p.validity.user_valid is False:
            self.user_valid.setCurrentIndex(2)
        else:
            self.user_valid.setCurrentIndex(0)
        self.include_box.setChecked(p.reduced.include_in_curve)
        self.user_valid.blockSignals(False)
        self.include_box.blockSignals(False)
        self.note_edit.blockSignals(True)
        self.note_edit.setPlainText(p.validity.user_note)
        self.note_edit.blockSignals(False)

        lines = [f"[{f.severity.upper()}]  {f.code} — {f.message}" for f in p.validity.flags]
        self.flag_view.setPlainText("\n".join(lines) if lines else "No flags. Point looks stable.")
        meta_lines = [f"{k}: {v}" for k, v in p.raw_meta.items() if not isinstance(v, (list, dict))]
        self.meta_view.setPlainText("\n".join(meta_lines) or "—")

        row = display_row(p, self.session.stand)
        stand = self.session.stand
        self.sel_name.setText(p.point_id)
        self._set_metric(self.m_q, row["Q"], stand.display_flow_unit)
        self._set_metric(self.m_h, row["H"], stand.display_head_unit)
        if self._is_npsh():
            self._set_metric(self.m_p, row["NPSHA"], stand.display_head_unit)
            self._set_metric(self.m_e, p.reduced.valve_pct, "%")
        elif self._is_mech():
            mech = getattr(self, "_mech", None) or assess_mechanical(self.session)
            stn = None
            if mech.stations and 0 <= self._selected_cluster < len(mech.stations):
                stn = mech.stations[self._selected_cluster]
            self._set_metric(self.m_q, row["Q"], stand.display_flow_unit)
            self._set_metric(self.m_h, (stn.duration_s / 60.0) if stn else None, "min")
            self._set_metric(self.m_p, stn.max_vib_ips if stn else None, "in/s")
            self._set_metric(self.m_e, stn.max_temp_f if stn else None, "°F")
        else:
            self._set_metric(self.m_p, row["P"], stand.display_power_unit)
            self._set_metric(self.m_e, row["eta_pct"], "%")
        self.wave_caption.setText(
            f"Waveforms   ·   {p.point_id}   ·   "
            f"dashed line = mean, dotted = HI {stand.acceptance_grade} fluctuation band"
        )
        self._draw_waveforms(p)
        self._draw_curves()
        self.statusBar().showMessage(
            f"{p.point_id}   valid={p.validity.is_valid}   in curve={p.reduced.include_in_curve}"
        )

    def _draw_waveforms(self, point) -> None:
        self.wave_plot.clear()
        names = [n for n in WAVE_ORDER if n in point.waveforms]
        names.extend(n for n in point.waveforms if n not in names)
        if self._is_mech():
            keep = {
                "flow", "speed",
                "vib_de_h", "vib_de_v", "vib_de_a",
                "vib_nde_h", "vib_nde_v", "vib_nde_a",
                "vib_motor_h", "vib_motor_v",
                "bearing_temp_de", "bearing_temp_nde", "ambient_temp",
            }
            names = [n for n in names if n in keep]
        if not names:
            return
        grade = self.session.stand.acceptance_grade if self.session else "2B"
        n = len(names)
        cols = 2 if n > 4 else 1
        pens = [NAVY, TEAL, PLUM, AMBER, "#2C3E50", "#2471A3"]
        for i, name in enumerate(names):
            wf = point.waveforms[name]
            r, c = divmod(i, cols)
            plt = self.wave_plot.addPlot(row=r, col=c)
            plt.showGrid(x=True, y=True, alpha=0.2)
            unit = f"  {wf.unit}" if wf.unit else ""
            plt.setLabel("left", f"{name.replace('_', ' ')}{unit}")
            t = wf.t if wf.t is not None else np.arange(wf.y.size)
            plt.plot(t, wf.y, pen=pg.mkPen(pens[i % len(pens)], width=1.4))
            m = point.waveform_metrics.get(name, {})
            if "mean" in m and np.isfinite(m["mean"]):
                plt.addLine(y=m["mean"], pen=pg.mkPen("#6B7C8A", style=Qt.DashLine, width=1))
            limit = fluctuation_limit_pct(grade, name)
            if limit and "mean" in m and np.isfinite(m["mean"]) and abs(m["mean"]) > 1e-12:
                amp = abs(m["mean"]) * limit / 100.0
                plt.addLine(y=m["mean"] + amp, pen=pg.mkPen(RED, style=Qt.DotLine))
                plt.addLine(y=m["mean"] - amp, pen=pg.mkPen(RED, style=Qt.DotLine))
            if r < (n - 1) // cols:
                plt.hideAxis("bottom")
            else:
                plt.setLabel("bottom", "time s")
            plt.getAxis("left").setWidth(86)

    def _xy_points(self):
        assert self.session is not None
        stand = self.session.stand
        included, excluded, selected = [], [], None
        for i, pt in enumerate(self.session.points):
            row = display_row(pt, stand)
            if row["Q"] is None:
                continue
            triple = (row["Q"], row["H"], row["P"], row["eta_pct"])
            if i == self._selected:
                selected = triple
            if pt.reduced.include_in_curve:
                included.append(triple)
            else:
                excluded.append(triple)
        return included, excluded, selected

    def _draw_curves(self) -> None:
        for plt in (self.h_plot, self.p_plot, self.e_plot):
            plt.clear()
            plt.enableAutoRange()
            plt.addLegend(offset=(6, 6))
        if self.session is None:
            return
        if self._is_npsh():
            self._draw_npsh()
            return
        if self._is_mech():
            self._draw_mech()
            return
        stand = self.session.stand
        included, excluded, selected = self._xy_points()
        fits = fit_session(self.session)

        def scatter(plt, pts, idx, **kw):
            xs = [t[0] for t in pts if t[idx] is not None]
            ys = [t[idx] for t in pts if t[idx] is not None]
            if xs:
                plt.plot(xs, ys, pen=None, **kw)

        scatter(self.h_plot, included, 1, symbol="o", symbolBrush=NAVY, symbolSize=10, name="included")
        scatter(self.h_plot, excluded, 1, symbol="x", symbolBrush=RED, symbolSize=12, name="excluded")
        scatter(self.p_plot, included, 2, symbol="o", symbolBrush=TEAL, symbolSize=10, name="included")
        scatter(self.p_plot, excluded, 2, symbol="x", symbolBrush=RED, symbolSize=12, name="excluded")
        scatter(self.e_plot, included, 3, symbol="o", symbolBrush=PLUM, symbolSize=10, name="included")
        scatter(self.e_plot, excluded, 3, symbol="x", symbolBrush=RED, symbolSize=12, name="excluded")

        if fits.get("H") is not None:
            qg = [from_si_flow(float(v), stand.display_flow_unit) for v in fits["H"].q_grid]
            hg = [from_si_length(float(v), stand.display_head_unit) for v in fits["H"].y_grid]
            self.h_plot.plot(qg, hg, pen=pg.mkPen(NAVY, width=2.4), name="fit")
            self.h_eq.setText(fit_label(fits["H"], "H"))
        else:
            self.h_eq.setText("H — not enough included points to fit")
        if fits.get("P") is not None:
            qg = [from_si_flow(float(v), stand.display_flow_unit) for v in fits["P"].q_grid]
            pg_ = [from_si_power(float(v), stand.display_power_unit) for v in fits["P"].y_grid]
            self.p_plot.plot(qg, pg_, pen=pg.mkPen(TEAL, width=2.4), name="fit")
            self.p_eq.setText(fit_label(fits["P"], "P"))
        else:
            self.p_eq.setText("P — not enough included points to fit")
        if fits.get("eta") is not None:
            qg = [from_si_flow(float(v), stand.display_flow_unit) for v in fits["eta"].q_grid]
            eg = [float(v) * 100.0 for v in fits["eta"].y_grid]
            self.e_plot.plot(qg, eg, pen=pg.mkPen(PLUM, width=2.4), name="fit")
            self.e_eq.setText(fit_label(fits["eta"], "η"))
        else:
            self.e_eq.setText("η — not enough included points to fit")

        if stand.rated_flow:
            if stand.rated_head:
                self.h_plot.plot(
                    [stand.rated_flow], [stand.rated_head],
                    pen=None, symbol="s", symbolBrush=AMBER, symbolSize=12, name="guarantee",
                )
            if stand.rated_power:
                self.p_plot.plot(
                    [stand.rated_flow], [stand.rated_power],
                    pen=None, symbol="s", symbolBrush=AMBER, symbolSize=12, name="guarantee",
                )
            if stand.rated_efficiency_pct:
                self.e_plot.plot(
                    [stand.rated_flow], [stand.rated_efficiency_pct],
                    pen=None, symbol="s", symbolBrush=AMBER, symbolSize=12, name="guarantee",
                )

        if selected is not None:
            q_s = selected[0]
            mark = dict(pen=None, symbol="o", symbolBrush="#F5C518",
                        symbolPen=pg.mkPen("#7A5B00", width=2), symbolSize=16, name="selected")
            if selected[1] is not None:
                self.h_plot.plot([q_s], [selected[1]], **mark)
            if selected[2] is not None:
                self.p_plot.plot([q_s], [selected[2]], **mark)
            if selected[3] is not None:
                self.e_plot.plot([q_s], [selected[3]], **mark)

        q_unit = stand.display_flow_unit
        self.h_plot.setLabel("bottom", f"Q ({q_unit})")
        self.h_plot.setLabel("left", f"H ({stand.display_head_unit})")
        self.p_plot.setLabel("bottom", f"Q ({q_unit})")
        self.p_plot.setLabel("left", f"P ({stand.display_power_unit})")
        self.e_plot.setLabel("bottom", f"Q ({q_unit})")
        self.e_plot.setLabel("left", "η (%)")
        if self.session.nfpa20:
            self._draw_nfpa(stand)

    def _draw_npsh(self) -> None:
        assert self.session is not None
        stand = self.session.stand
        h_unit = stand.display_head_unit
        q_unit = stand.display_flow_unit
        clusters = self._npsh_clusters or cluster_npsh(self.session)
        self._npsh_clusters = clusters
        if not clusters:
            self.h_eq.setText("No flow families yet")
            self.p_eq.setText("NPSH3 vs flow")
            return
        if self._selected_cluster >= len(clusters):
            self._selected_cluster = 0
        cl = clusters[self._selected_cluster]
        selected_pt = self.session.points[self._selected] if self.session.points else None

        # Overview: every flow's NPSH3
        q3, n3 = [], []
        for i, c in enumerate(clusters):
            if c.npsh3_display is None:
                continue
            q3.append(c.q_display)
            n3.append(c.npsh3_display)
            brush = AMBER if i == self._selected_cluster else TEAL
            size = 16 if i == self._selected_cluster else 10
            self.p_plot.plot([c.q_display], [c.npsh3_display], pen=None,
                             symbol="o", symbolBrush=brush, symbolSize=size,
                             name=c.flow_label if i == self._selected_cluster else None)
        if len(q3) >= 2:
            order = np.argsort(q3)
            self.p_plot.plot([q3[j] for j in order], [n3[j] for j in order],
                             pen=pg.mkPen(TEAL, width=2.4), name="NPSH3")
        shop = (self.session.raw_meta or {}).get("shoptech") or {}
        try:
            from ..ingest import coerce_number
            npshr = coerce_number(shop.get("DESIGN NPSHR 1"))
        except Exception:
            npshr = None
        if stand.rated_flow and npshr:
            self.p_plot.plot([stand.rated_flow], [npshr], pen=None, symbol="s",
                             symbolBrush=AMBER, symbolSize=12, name="catalog NPSHr")

        # Detail: only the selected flow family. Y = head, X = NPSHA.
        xs_in, ys_in, xs_out, ys_out = [], [], [], []
        for npsha_m, head_m, pt in cl.samples or []:
            x = from_si_length(npsha_m, h_unit)
            y = from_si_length(head_m, h_unit)
            if pt.reduced.include_in_curve:
                xs_in.append(x); ys_in.append(y)
            else:
                xs_out.append(x); ys_out.append(y)
        if xs_in:
            order = np.argsort(xs_in)[::-1]  # high NPSHA (non-cav) on the right
            self.h_plot.plot([xs_in[j] for j in order], [ys_in[j] for j in order],
                             pen=pg.mkPen(NAVY, width=2.4), name=cl.flow_label)
            self.h_plot.plot(xs_in, ys_in, pen=None, symbol="o", symbolBrush=NAVY, symbolSize=9)
        if xs_out:
            self.h_plot.plot(xs_out, ys_out, pen=None, symbol="x", symbolBrush=RED, symbolSize=11, name="excluded")

        if cl.h0_display is not None:
            h3 = cl.h0_display * (1.0 - cl.drop_pct / 100.0)
            self.h_plot.addLine(y=cl.h0_display, pen=pg.mkPen("#8A9AAA", style=Qt.DashLine))
            drop_line = pg.InfiniteLine(pos=h3, angle=0, pen=pg.mkPen(RED, width=2, style=Qt.DashLine))
            self.h_plot.addItem(drop_line)
            label = pg.TextItem(f"H0 − {cl.drop_pct:g}%  ({h3:.2f} {h_unit})", color=RED, anchor=(0, 1))
            xmin = min(xs_in + xs_out) if (xs_in or xs_out) else 0.0
            label.setPos(xmin, h3)
            self.h_plot.addItem(label)
            if cl.npsh3_display is not None:
                self.h_plot.plot([cl.npsh3_display], [h3], pen=None, symbol="d",
                                 symbolBrush=AMBER, symbolSize=14, name="NPSH3")

        if selected_pt is not None and selected_pt.reduced.npsha_m is not None and selected_pt.reduced.head_m is not None:
            self.h_plot.plot(
                [from_si_length(selected_pt.reduced.npsha_m, h_unit)],
                [from_si_length(selected_pt.reduced.head_m, h_unit)],
                pen=None, symbol="o", symbolBrush="#F5C518",
                symbolPen=pg.mkPen("#7A5B00", width=2), symbolSize=16, name="selected step",
            )

        self.p_plot.setLabel("bottom", f"Q ({q_unit})")
        self.p_plot.setLabel("left", f"NPSH3 ({h_unit})")
        self.h_plot.setLabel("bottom", f"NPSHA ({h_unit})")
        self.h_plot.setLabel("left", f"Head ({h_unit})")
        n3txt = f"{cl.npsh3_display:.2f} {h_unit}" if cl.npsh3_display is not None else "not reached"
        self.p_eq.setText(f"Selected flow {cl.flow_label}  ·  NPSH3 = {n3txt}")
        self.h_eq.setText(
            f"{cl.flow_label}: non-cav head H0 = {cl.h0_display:.2f} {h_unit}. "
            f"Red dashed line is {cl.drop_pct:g}% down on the HEAD axis. "
            f"NPSH3 is where this family's curve crosses that line."
        )

    def _draw_mech(self) -> None:
        assert self.session is not None
        mech = getattr(self, "_mech", None) or assess_mechanical(self.session)
        self._mech = mech
        if not self.session.points:
            return
        idx = min(self._selected, len(self.session.points) - 1)
        point = self.session.points[idx]
        por = mech.vib_limit_ips
        peak = por * math.sqrt(2.0) if por else None
        colors = {"vib_x": NAVY, "vib_y": TEAL, "vib_z": PLUM}

        # LEFT: time waveform of X/Y/Z with ± peak-equivalent of the HI RMS limit
        any_wf = False
        for key, label in (("vib_x", "X"), ("vib_y", "Y"), ("vib_z", "Z")):
            wf = point.waveforms.get(key)
            if wf is None:
                continue
            any_wf = True
            fs = float(wf.sample_rate_hz or 0.0)
            t = wf.t if wf.t is not None else (
                np.arange(wf.y.size) / fs if fs else np.arange(wf.y.size)
            )
            y = np.asarray(wf.y, dtype=float)
            y = y - np.nanmean(y)
            self.h_plot.plot(t, y, pen=pg.mkPen(colors[key], width=1.2), name=label)
        if peak:
            self.h_plot.addLine(y=peak, pen=pg.mkPen(RED, width=2, style=Qt.DashLine))
            self.h_plot.addLine(y=-peak, pen=pg.mkPen(RED, width=2, style=Qt.DashLine))
        self.h_plot.setLabel("bottom", "time (s)")
        self.h_plot.setLabel("left", "velocity in/s")

        # RIGHT: FFT of the same snapshot
        for key, label in (("vib_x", "X"), ("vib_y", "Y"), ("vib_z", "Z")):
            wf = point.waveforms.get(key)
            if wf is None:
                continue
            fs = float(wf.sample_rate_hz or 5000.0)
            freq, mag = vibration_fft(wf.y, fs)
            self.p_plot.plot(freq, mag, pen=pg.mkPen(colors[key], width=1.4), name=label)
        if por:
            self.p_plot.addLine(y=por, pen=pg.mkPen(RED, width=2, style=Qt.DashLine))
        n_rpm = point.reduced.n_rpm
        if n_rpm:
            self.p_plot.addLine(x=n_rpm / 60.0, pen=pg.mkPen(AMBER, width=1.2, style=Qt.DotLine))
        self.p_plot.setLabel("bottom", "frequency (Hz)")
        self.p_plot.setLabel("left", "amplitude in/s")
        self.p_plot.setXRange(0, 400)

        brg = None
        case = None
        if "bearing_temp" in point.waveforms:
            brg = float(np.nanmean(point.waveforms["bearing_temp"].y))
        if "casing_temp" in point.waveforms:
            case = float(np.nanmean(point.waveforms["casing_temp"].y))
        bits = [point.point_id]
        if brg is not None:
            bits.append(f"bearing {brg:.0f} °F")
        if case is not None:
            bits.append(f"casing/bowl {case:.0f} °F")
        self.h_eq.setText(
            f"{'  ·  '.join(bits)}. Red dashed = ± peak equivalent of HI overall "
            f"{por:.2f} in/s rms ({peak:.2f} in/s peak)."
            if peak else "No vibration channels on this snapshot."
        )
        self.p_eq.setText(
            f"Spectrum to 400 Hz (HI band is 10–1000 Hz). Red dashed = overall RMS limit "
            f"{por:.2f} in/s. Dotted vertical = 1× running speed."
        )
        if not any_wf:
            self.h_eq.setText("No X/Y/Z vibration waveforms on this snapshot.")

    def _update_guarantee(self) -> None:
        if self.session is None:
            return
        if self._is_mech():
            mech = getattr(self, "_mech", None) or assess_mechanical(self.session)
            sign = "signed" if self.session.mech_intent_met else "not signed"
            self.guarantee_label.setText(mech.summary + "   ·   intent " + sign + "\n" + mech.intent_summary)
            return
        if self._is_npsh():
            clusters = cluster_npsh(self.session)
            bits = [f"NPSH3 @ {c.flow_label} = {c.npsh3_display:.2f} {self.session.stand.display_head_unit}"
                    if c.npsh3_display is not None else f"NPSH3 @ {c.flow_label} not reached"
                    for c in clusters]
            self.guarantee_label.setText("   ·   ".join(bits) or "No NPSH3 clusters yet")
            return
        g = check_guarantee(self.session)
        bits = [f"Grade {g.grade}"]
        for label, val in (("H(QG)", g.h_pass), ("Q(HG)", g.q_pass), ("P", g.p_pass), ("η", g.eta_pass)):
            if val is None:
                bits.append(f"{label} n/a")
            else:
                bits.append(f"{label} {'PASS' if val else 'FAIL'}")
        self.guarantee_label.setText("   ·   ".join(bits))
        if self.session.nfpa20 and not self._is_npsh():
            nf = nfpa_points(self.session)
            extra = []
            for c in nf:
                if c.passed is True:
                    extra.append(f"NFPA {c.name} PASS")
                elif c.passed is False:
                    extra.append(f"NFPA {c.name} FAIL")
                else:
                    extra.append(f"NFPA {c.name} n/a")
            if extra:
                self.guarantee_label.setText(self.guarantee_label.text() + "   ·   " + "   ·   ".join(extra))

    def _current_point(self):
        if self.session is None:
            return None
        if self._is_npsh() or self._is_mech():
            if 0 <= self._selected < len(self.session.points):
                return self.session.points[self._selected]
            return None
        rows = self.point_table.selectionModel().selectedRows()
        if not rows:
            return None
        idx = rows[0].row()
        if idx < 0 or idx >= len(self.session.points):
            return None
        return self.session.points[idx]

    def _apply_override(self) -> None:
        p = self._current_point()
        if p is None:
            return
        mode = self.user_valid.currentIndex()
        if mode == 0:
            p.validity.user_valid = None
        elif mode == 1:
            p.validity.user_valid = True
        else:
            p.validity.user_valid = False
        p.reduced.include_in_curve = bool(self.include_box.isChecked())
        if p.validity.user_valid is False:
            p.reduced.include_in_curve = False
            self.include_box.blockSignals(True)
            self.include_box.setChecked(False)
            self.include_box.blockSignals(False)
        self._fill_table()
        self._fill_tree()
        self._draw_curves()
        self._update_guarantee()

    def _apply_note(self) -> None:
        p = self._current_point()
        if p is None:
            return
        p.validity.user_note = self.note_edit.toPlainText()

    def _change_grade(self, grade: str) -> None:
        if self.session is None:
            return
        self.session.stand.acceptance_grade = grade
        assess_session(self.session)
        reduce_session(self.session)
        self._refresh_all()

    def _change_degree(self) -> None:
        if self.session is None:
            return
        self.session.fit_degree = int(self.degree_box.currentData())
        self._draw_curves()
        self._update_guarantee()
        self.statusBar().showMessage(f"Fit degree set to {self.session.fit_degree}")

    def _apply_intent(self) -> None:
        if self.session is None:
            return
        self.session.mech_intent_met = self.intent_box.isChecked()
        self.session.mech_intent_note = self.note_edit.toPlainText()
        self._update_guarantee()

    def _toggle_nfpa(self) -> None:
        if self.session is None:
            return
        self.session.nfpa20 = self.nfpa_box.isChecked()
        self._draw_curves()
        self._update_guarantee()

    def _draw_nfpa(self, stand) -> None:
        checks = nfpa_points(self.session)
        for chk in checks:
            color = "#2E7D4F" if chk.passed else ("#B42318" if chk.passed is False else AMBER)
            self.h_plot.plot(
                [chk.q_display], [chk.h_limit_display],
                pen=None, symbol="t", symbolBrush=color, symbolSize=13, name=chk.name,
            )
            if chk.h_actual_display is not None:
                self.h_plot.plot(
                    [chk.q_display], [chk.h_actual_display],
                    pen=None, symbol="o", symbolBrush=color, symbolSize=8,
                )
        if stand.rated_flow and stand.rated_head:
            # faint NFPA envelope: rated and 65% at 150%
            self.h_plot.plot(
                [0, stand.rated_flow, 1.5 * stand.rated_flow],
                [1.4 * stand.rated_head, stand.rated_head, 0.65 * stand.rated_head],
                pen=pg.mkPen(AMBER, width=1.2, style=Qt.DotLine), name="NFPA 20 limit",
            )

    def _show_hydraulics_help(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Hydraulic calculation basis")
        dlg.resize(720, 640)
        text = QTextBrowser()
        text.setOpenExternalLinks(False)
        text.setHtml(HYDRAULICS_HELP)
        lay = QVBoxLayout(dlg)
        lay.addWidget(text)
        close = QPushButton("Close")
        close.clicked.connect(dlg.accept)
        lay.addWidget(close, alignment=Qt.AlignRight)
        dlg.exec()



def run_app(argv: list[str] | None = None) -> int:
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(APP_QSS)
    win = MainWindow()
    win.show()
    return app.exec()
