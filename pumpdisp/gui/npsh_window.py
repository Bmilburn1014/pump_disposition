"""NPSH Step 4 / 5 window.

Plots NPSH3 vs flow from the points the engineer accepted in Step 3.
Before stamp the engineer enters the expected NPSH at a stated flow so the
program can compare and flag an override if they pass a miss.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..npsh import cluster_npsh
from ..report import write_report
from ..test_log import append_stamp

NAVY = "#16324F"
TEAL = "#1F6F73"
RED = "#B42318"

STAMPS = ["PASS", "FAIL", "INVALID", "REVIEW", "CUSTOMER WITNESS", "HOLD — retest"]


class NpshWindow(QMainWindow):
    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.setWindowTitle("NPSH — Step 4 / 5")
        self.resize(1100, 720)
        self._build()
        self._redraw()

    def _build(self) -> None:
        root = QWidget()
        lay = QVBoxLayout(root)
        lay.setContentsMargins(12, 12, 12, 12)

        self.verdict = QLabel("NPSH3 —")
        self.verdict.setAlignment(Qt.AlignCenter)
        self.verdict.setMinimumHeight(44)
        self.verdict.setStyleSheet(
            "font-size:20px; font-weight:700; padding:8px; border-radius:8px; background:#F4F6F8;"
        )
        lay.addWidget(self.verdict)

        self.plot = pg.PlotWidget(title="NPSH3 vs flow  ·  accepted points")
        self.plot.setBackground("#F7F9FB")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setMinimumHeight(320)
        lay.addWidget(self.plot, 1)

        margin = QHBoxLayout()
        margin.addWidget(QLabel("Site NPSHA (optional)"))
        self.npsha = QDoubleSpinBox()
        self.npsha.setRange(0, 200)
        self.npsha.setDecimals(1)
        self.npsha.setSuffix(" ft")
        self.npsha.setSpecialValueText("not provided")
        self.npsha.valueChanged.connect(self._redraw)
        margin.addWidget(self.npsha)
        margin.addStretch(1)
        lay.addLayout(margin)

        expect = QHBoxLayout()
        expect.addWidget(QLabel("EXPECTED NPSH"))
        self.exp_npsh = QDoubleSpinBox()
        self.exp_npsh.setRange(0, 200)
        self.exp_npsh.setDecimals(2)
        self.exp_npsh.setSuffix(" ft")
        self.exp_npsh.valueChanged.connect(self._redraw)
        expect.addWidget(self.exp_npsh)
        expect.addWidget(QLabel("at flow"))
        self.exp_q = QDoubleSpinBox()
        self.exp_q.setRange(0, 50000)
        self.exp_q.setDecimals(1)
        self.exp_q.setSuffix(" gpm")
        rated = self.session.stand.rated_flow or 0
        if rated:
            self.exp_q.setValue(float(rated))
        self.exp_q.valueChanged.connect(self._redraw)
        expect.addWidget(self.exp_q)
        expect.addStretch(1)
        lay.addLayout(expect)

        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setStyleSheet("color:#4A5A68; font-size:13px;")
        lay.addWidget(self.detail)

        stamp_row = QHBoxLayout()
        stamp_row.addWidget(QLabel("STAMP"))
        self.stamp = QComboBox()
        self.stamp.addItems(STAMPS)
        stamp_row.addWidget(self.stamp)
        btn = QPushButton("Stamp, save log & PDF")
        btn.clicked.connect(self._stamp)
        stamp_row.addWidget(btn)
        stamp_row.addStretch(1)
        lay.addLayout(stamp_row)

        self.setCentralWidget(root)

    def _redraw(self) -> None:
        clusters = [c for c in cluster_npsh(self.session) if c.npsh3_display is not None]
        self.plot.clear()
        self.plot.setLabel("bottom", "Flow (gpm)")
        self.plot.setLabel("left", "NPSH3 (ft)")
        if clusters:
            xs = [c.q_display for c in clusters]
            ys = [c.npsh3_display for c in clusters]
            self.plot.plot(xs, ys, pen=None, symbol="o", symbolBrush=NAVY, symbolSize=10)
        if self.npsha.value() > 0:
            self.plot.addItem(pg.InfiniteLine(
                pos=self.npsha.value(), angle=0,
                pen=pg.mkPen("#1F6F73", width=1.5, style=Qt.DashLine),
                label=f"Site NPSHA {self.npsha.value():.1f} ft",
            ))
            if len(xs) >= 2:
                order = np.argsort(xs)
                self.plot.plot(
                    [xs[i] for i in order], [ys[i] for i in order],
                    pen=pg.mkPen(NAVY, width=2),
                )
        # Expected point
        eq = self.exp_q.value()
        en = self.exp_npsh.value()
        if eq > 0 and en > 0:
            self.plot.plot(
                [eq], [en],
                pen=None, symbol="t", symbolSize=16,
                symbolBrush=None, symbolPen=pg.mkPen(RED, width=2),
            )
        self._evaluate(clusters)

    def _evaluate(self, clusters) -> None:
        eq = self.exp_q.value()
        en = self.exp_npsh.value()
        if not clusters:
            self._program_result = "INCOMPLETE"
            self.verdict.setText("INCOMPLETE  ·  no NPSH3 from accepted points")
            self.verdict.setStyleSheet(
                "font-size:20px; font-weight:700; color:#8A6A12; padding:8px; "
                "border-radius:8px; background:#F8E4C4;"
            )
            self.detail.setText("Accept points in the previous step that reach a 3% head drop.")
            return
        if eq <= 0 or en <= 0:
            self._program_result = "INCOMPLETE"
            self.verdict.setText("ENTER EXPECTED NPSH  ·  required before stamp")
            self.verdict.setStyleSheet(
                "font-size:20px; font-weight:700; color:#8A6A12; padding:8px; "
                "border-radius:8px; background:#F8E4C4;"
            )
            self.detail.setText("Enter the guaranteed NPSH and the flow it applies to.")
            return
        # Nearest cluster to the expected flow
        nearest = min(clusters, key=lambda c: abs(c.q_display - eq))
        measured = nearest.npsh3_display
        # Pass if measured NPSH3 <= expected (lower is better)
        ok = measured is not None and measured <= en + 0.05
        self._program_result = "MEETS" if ok else "FAIL"
        self._program_details = (
            f"measured NPSH3 {measured:.2f} ft at {nearest.q_display:.0f} gpm  ·  "
            f"expected {en:.2f} ft at {eq:.0f} gpm"
        )
        if ok:
            self.verdict.setText("MEETS EXPECTED NPSH")
            self.verdict.setStyleSheet(
                "font-size:20px; font-weight:700; color:#1B7A3A; padding:8px; "
                "border-radius:8px; background:#DCEFE2;"
            )
        else:
            self.verdict.setText("DOES NOT MEET EXPECTED NPSH")
            self.verdict.setStyleSheet(
                "font-size:20px; font-weight:700; color:#B42318; padding:8px; "
                "border-radius:8px; background:#F4D0CC;"
            )
        self.detail.setText(self._program_details)

    def _stamp(self) -> None:
        if self.exp_npsh.value() <= 0 or self.exp_q.value() <= 0:
            QMessageBox.warning(self, "NPSH", "Enter the expected NPSH and flow before stamping.")
            return
        stamp = self.stamp.currentText()
        program = getattr(self, "_program_result", "")
        overridden = program == "FAIL" and stamp == "PASS"
        path, _ = QFileDialog.getSaveFileName(self, "Save NPSH PDF", "npsh_test.pdf", "PDF (*.pdf)")
        if not path:
            return
        try:
            write_report(self.session, path, include_datasheets=False, include_calcs=False)
            log = append_stamp(
                self.session, stamp, pdf_path=path,
                program_result=program,
                program_details=getattr(self, "_program_details", ""),
                program_overridden=overridden,
            )
            flag = "  ·  PROGRAM OVERRIDDEN" if overridden else ""
            QMessageBox.information(self, "Stamped", f"Stamp {stamp}{flag}\n{log}")
        except Exception as exc:
            QMessageBox.critical(self, "Stamp failed", str(exc))
