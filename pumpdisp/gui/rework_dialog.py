"""Rework instruction picker for a performance test that did not pass.

Shown only after a non-PASS stamp on a performance curve. The engineer
checks the shop actions to take; the selection is written to the test log.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

# Impeller filings step in 1/32 in; trims step in 0.01 in.
STEP_32 = 1.0 / 32.0
REWORK_WITH_AMOUNT = [
    ("Trim impeller (radial)", "Single radial trim.", "in", 2, 0.01),
    ("Trim impeller (upper / lower)", "Axial or mixed-flow: supply both ends.", "in", 2, 0.01),
    ("Underfile vanes", "Thin the vane outlet to raise head.", "in", 5, STEP_32),
    ("Overfile vanes", "Grind the vane outlet to lower head.", "in", 5, STEP_32),
    ("Open wear ring clearance", "Increase running clearance.", "in", 4, 0.001),
    ("Close wear ring clearance", "Decrease running clearance.", "in", 4, 0.001),
]
REWORK_SIMPLE = [
    ("Balance impeller", "Dynamic balance before retest."),
    ("Clean and inspect", "Remove debris, check for damage."),
    ("Change test speed", "Retest at a different RPM."),
    ("Customer waiver", "Accept as-is; customer has waived the miss."),
    ("Retest after rework", "Schedule a retest once the rework is complete."),
]


class ReworkDialog(QDialog):
    def __init__(self, parent=None, program_result: str = "", details: str = "", prefill: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle("Rework instructions")
        self.resize(520, 560)
        lay = QVBoxLayout(self)

        title = QLabel("Pump did not pass. Select the rework instructions.")
        title.setStyleSheet("font-size:16px; font-weight:700; color:#B42318;")
        lay.addWidget(title)

        if program_result or details:
            info = QLabel(f"{program_result}  ·  {details}".strip(" ·"))
            info.setWordWrap(True)
            info.setStyleSheet("color:#4A5A68; font-size:12px;")
            lay.addWidget(info)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        host = QWidget()
        host_l = QVBoxLayout(host)
        self.boxes: list[tuple[QCheckBox, str]] = []
        self.amounts: dict[str, QDoubleSpinBox] = {}
        self.amounts_b: dict[str, QDoubleSpinBox] = {}
        for name, tip, unit, decimals, step in REWORK_WITH_AMOUNT:
            row = QHBoxLayout()
            box = QCheckBox(name)
            box.setToolTip(tip)
            row.addWidget(box)
            if "upper / lower" in name:
                spin_u = QDoubleSpinBox()
                spin_u.setRange(0, 5)
                spin_u.setDecimals(decimals)
                spin_u.setSingleStep(step)
                spin_u.setSuffix(f" {unit} upper")
                spin_u.setEnabled(False)
                spin_l = QDoubleSpinBox()
                spin_l.setRange(0, 5)
                spin_l.setDecimals(decimals)
                spin_l.setSingleStep(step)
                spin_l.setSuffix(f" {unit} lower")
                spin_l.setEnabled(False)
                box.toggled.connect(spin_u.setEnabled)
                box.toggled.connect(spin_l.setEnabled)
                row.addWidget(spin_u)
                row.addWidget(spin_l)
                self.amounts[name] = spin_u
                self.amounts_b[name] = spin_l
            else:
                spin = QDoubleSpinBox()
                spin.setRange(0, 5)
                spin.setDecimals(decimals)
                spin.setSingleStep(step)
                spin.setSuffix(f" {unit}")
                spin.setEnabled(False)
                box.toggled.connect(spin.setEnabled)
                row.addWidget(spin)
                self.amounts[name] = spin
            row.addStretch(1)
            host_l.addLayout(row)
            self.boxes.append((box, name))
        # Prefill trim from the menu-bar prediction when present
        if prefill and prefill.get("mode") in ("auto", "radial", "conical"):
            name = "Trim impeller (radial)" if prefill["mode"] != "conical" else "Trim impeller (upper / lower)"
            for box, n in self.boxes:
                if n == name:
                    box.setChecked(True)
                    if name in self.amounts and prefill.get("cut"):
                        self.amounts[name].setValue(prefill["cut"])
                    if name in self.amounts_b and prefill.get("cut2"):
                        self.amounts_b[name].setValue(prefill["cut2"])
                    break
        for name, tip in REWORK_SIMPLE:
            box = QCheckBox(name)
            box.setToolTip(tip)
            host_l.addWidget(box)
            self.boxes.append((box, name))
        host_l.addStretch(1)
        scroll.setWidget(host)
        lay.addWidget(scroll, 1)

        lay.addWidget(QLabel("Notes (optional)"))
        self.notes = QTextEdit()
        self.notes.setPlaceholderText("Anything else the shop needs to know…")
        self.notes.setMaximumHeight(80)
        lay.addWidget(self.notes)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Save rework")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def selected(self) -> list[dict]:
        out = []
        for box, name in self.boxes:
            if not box.isChecked():
                continue
            item = {"action": name}
            if name in self.amounts:
                item["amount"] = self.amounts[name].value()
                item["unit"] = "in"
            if name in self.amounts_b:
                item["amount_lower"] = self.amounts_b[name].value()
            out.append(item)
        return out

    def note_text(self) -> str:
        return self.notes.toPlainText().strip()
