"""Mechanical-run Step 4 / 5 window.

Plots total vibration magnitude against HI 9.6.3 / 9.6.4 shop limits
(pump type selectable) and bearing temperature against max / rise limits.
The engineer enters the contracted run time; the program compares it to the
elapsed time between the first and last point in the TDMS.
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

from ..mechanical import VIB_AXES, _wf_mean, _wf_rms, vibration_fft
from ..report import write_report
from ..test_log import append_stamp

NAVY = "#16324F"
TEAL = "#1F6F73"
RED = "#B42318"
AMBER = "#C47B16"

# HI 9.6.4 factory POR overall RMS velocity (in/s). Shop defaults by type.
PUMP_TYPES = {
    "OH / BB  ·  rigid  ·  POR": 0.15,
    "OH / BB  ·  flexible  ·  POR": 0.20,
    "VS  ·  vertical turbine  ·  specified location": 0.20,
    "BB  ·  multistage  ·  POR": 0.15,
}
TEMP_MAX_F = 180.0
TEMP_RISE_F = 70.0

STAMPS = ["PASS", "FAIL", "INVALID", "REVIEW", "CUSTOMER WITNESS", "HOLD — retest"]


class MechWindow(QMainWindow):
    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.setWindowTitle("Mechanical run — Step 4 / 5")
        self.resize(1200, 820)
        self._build()
        self._redraw()

    def _build(self) -> None:
        root = QWidget()
        lay = QVBoxLayout(root)
        lay.setContentsMargins(12, 12, 12, 12)

        tools = QHBoxLayout()
        tools.addWidget(QLabel("PUMP TYPE"))
        self.ptype = QComboBox()
        self.ptype.addItems(list(PUMP_TYPES.keys()))
        if self.session.stand.pump_family == "vertical_turbine":
            self.ptype.setCurrentIndex(2)
        self.ptype.currentIndexChanged.connect(self._redraw)
        tools.addWidget(self.ptype)
        tools.addSpacing(16)
        tools.addWidget(QLabel("EXPECTED RUN"))
        self.exp_min = QDoubleSpinBox()
        self.exp_min.setRange(1, 480)
        self.exp_min.setDecimals(0)
        self.exp_min.setSuffix(" min")
        self.exp_min.setValue(float(getattr(self.session.stand, "mech_required_minutes", None) or 30))
        self.exp_min.valueChanged.connect(self._redraw)
        tools.addWidget(self.exp_min)
        tools.addStretch(1)
        lay.addLayout(tools)

        self.verdict = QLabel("MECHANICAL RUN —")
        self.verdict.setAlignment(Qt.AlignCenter)
        self.verdict.setMinimumHeight(44)
        self.verdict.setStyleSheet(
            "font-size:20px; font-weight:700; padding:8px; border-radius:8px; background:#F4F6F8;"
        )
        lay.addWidget(self.verdict)

        plots = QHBoxLayout()
        self.v_plot = pg.PlotWidget(title="Vibration magnitude  ·  HI shop limit")
        self.fft_plot = pg.PlotWidget(title="FFT  ·  selected point  ·  HI limit")
        self.t_plot = pg.PlotWidget(title="Bearing temperature")
        for p in (self.v_plot, self.fft_plot, self.t_plot):
            p.setBackground("#F7F9FB")
            p.showGrid(x=True, y=True, alpha=0.25)
            p.setMinimumHeight(260)
        plots.addWidget(self.v_plot)
        plots.addWidget(self.fft_plot)
        plots.addWidget(self.t_plot)
        lay.addLayout(plots, 1)

        self.causes = QLabel("")
        self.causes.setWordWrap(True)
        self.causes.setStyleSheet(
            "font-size:12px; color:#1B2A3A; background:#F8FAFB; "
            "border:1px solid #E4E9EE; border-radius:6px; padding:8px;"
        )
        lay.addWidget(self.causes)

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

    def _elapsed_min(self) -> float | None:
        """Minutes between first and last point from TDMS timestamps or durations."""
        times = []
        for p in self.session.points:
            meta = p.raw_meta or {}
            for key in ("PointStart", "point_start", "pointstart"):
                if meta.get(key):
                    try:
                        from datetime import datetime
                        ts = datetime.fromisoformat(str(meta[key])[:26])
                        times.append(ts.timestamp())
                        break
                    except Exception:
                        pass
            else:
                dur = meta.get("PointDuration")
                if dur:
                    times.append(float(dur) + (times[-1] if times else 0.0))
        if len(times) >= 2:
            return (max(times) - min(times)) / 60.0
        if times:
            return times[0] / 60.0
        return None

    def _running_hz(self) -> float:
        """1× running speed in Hz from the speed channel or rated RPM."""
        for p in self.session.points:
            if not p.reduced.include_in_curve:
                continue
            if p.reduced.n_rpm:
                return p.reduced.n_rpm / 60.0
            wf = p.waveforms.get("speed")
            if wf is not None:
                y = np.asarray(wf.y, dtype=float)
                y = y[np.isfinite(y)]
                if y.size:
                    return float(np.mean(y)) / 60.0
        return (self.session.stand.rated_speed_rpm or 1780.0) / 60.0

    def _fft_point(self):
        """Worst accepted point by vibration magnitude, or the last accepted."""
        best = None
        best_mag = -1.0
        for p in self.session.points:
            if not p.reduced.include_in_curve:
                continue
            axes = [_wf_rms(p, k) for k, _ in VIB_AXES]
            axes = [a for a in axes if a is not None]
            if not axes:
                continue
            mag = float(np.sqrt(sum(a * a for a in axes)))
            if mag > best_mag:
                best_mag = mag
                best = p
        return best

    def _suggest_cause(self, freq_hz: float, one_x: float) -> str:
        """Common shop causes for a spike at freq_hz relative to 1× speed."""
        if one_x <= 0:
            return "unknown (no speed)"
        ratio = freq_hz / one_x
        if ratio < 0.45:
            return "sub-synchronous — oil whirl, looseness, or rub"
        if 0.9 <= ratio <= 1.1:
            return "1× — unbalance, misalignment, bent shaft, or resonance"
        if 1.9 <= ratio <= 2.1:
            return "2× — misalignment or mechanical looseness"
        if 2.8 <= ratio <= 3.2:
            return "3× — looseness or coupling wear"
        # Blade pass: typically 5–7 vanes
        for vanes in (5, 6, 7):
            if abs(ratio - vanes) <= 0.3:
                return f"~{vanes}× — vane-pass; recirculation, impeller damage, or hydraulic unbalance"
        if ratio > 10:
            return "high frequency — cavitation, bearing defect, or flow turbulence"
        return f"{ratio:.1f}× — check harmonics or structural resonance"

    def _draw_fft(self, limit: float) -> None:
        self.fft_plot.clear()
        self.fft_plot.setLabel("bottom", "Frequency (Hz)")
        self.fft_plot.setLabel("left", "Amplitude (in/s)")
        point = self._fft_point()
        if point is None:
            self.causes.setText("No accepted point with vibration data for FFT.")
            return
        # Use the strongest axis for the spectrum
        best_key, best_rms = None, -1.0
        for key, _ in VIB_AXES:
            rms = _wf_rms(point, key)
            if rms is not None and rms > best_rms:
                best_rms, best_key = rms, key
        if best_key is None:
            self.causes.setText("No vibration waveform on the selected point.")
            return
        wf = point.waveforms[best_key]
        fs = float(getattr(wf, "fs", 0) or 5000.0)
        freq, mag = vibration_fft(wf.y, fs)
        if freq.size < 4:
            self.causes.setText("Waveform too short for FFT.")
            return
        self.fft_plot.plot(freq, mag, pen=pg.mkPen(NAVY, width=1.4))
        # HI overall limit as a reference line (not a spectral limit, but the shop ceiling)
        self.fft_plot.plot(
            [freq.min(), freq.max()], [limit, limit],
            pen=pg.mkPen(RED, width=1.6, style=Qt.DashLine),
        )
        # Mark 1× and find peaks
        one_x = self._running_hz()
        if one_x > 0:
            self.fft_plot.addLine(x=one_x, pen=pg.mkPen(AMBER, width=1, style=Qt.DotLine))
        # Simple peak pick: local maxima above 15% of max
        peaks = []
        if mag.size > 4:
            thresh = max(0.02, 0.15 * float(np.max(mag)))
            for i in range(1, len(mag) - 1):
                if mag[i] >= thresh and mag[i] >= mag[i - 1] and mag[i] >= mag[i + 1]:
                    peaks.append((float(freq[i]), float(mag[i])))
        peaks.sort(key=lambda p: -p[1])
        lines = [f"FFT of {point.point_id}  ·  {best_key}  ·  1× = {one_x:.1f} Hz  ·  dashed red = HI overall limit {limit:.2f} in/s"]
        for f, a in peaks[:5]:
            cause = self._suggest_cause(f, one_x)
            flag = "  ABOVE LIMIT" if a > limit else ""
            lines.append(f"  {f:.1f} Hz  ({a:.3f} in/s){flag}  —  {cause}")
        self.causes.setText("\n".join(lines) if lines else "No significant spikes.")
        """Minutes between first and last point from TDMS timestamps or durations."""
        times = []
        for p in self.session.points:
            meta = p.raw_meta or {}
            for key in ("PointStart", "point_start", "pointstart"):
                if meta.get(key):
                    try:
                        from datetime import datetime
                        ts = datetime.fromisoformat(str(meta[key])[:26])
                        times.append(ts.timestamp())
                        break
                    except Exception:
                        pass
            else:
                dur = meta.get("PointDuration")
                if dur:
                    times.append(float(dur) + (times[-1] if times else 0.0))
        if len(times) >= 2:
            return (max(times) - min(times)) / 60.0
        if times:
            return times[0] / 60.0
        return None

    def _vib_magnitude(self) -> list[tuple[float, float]]:
        """Total magnitude = RSS of X/Y/Z overall RMS, per accepted point."""
        out = []
        for i, p in enumerate(self.session.points):
            if not p.reduced.include_in_curve:
                continue
            axes = []
            for key, _ in VIB_AXES:
                v = _wf_rms(p, key)
                if v is not None:
                    axes.append(v)
            if not axes:
                continue
            mag = float(np.sqrt(sum(a * a for a in axes)))
            out.append((float(i), mag))
        return out

    def _temps(self) -> list[tuple[float, float]]:
        out = []
        for i, p in enumerate(self.session.points):
            if not p.reduced.include_in_curve:
                continue
            t = _wf_mean(p, "bearing_temp")
            if t is None:
                continue
            # Convert C to F if the channel looks like Celsius
            wf = p.waveforms.get("bearing_temp")
            unit = (wf.unit or "").lower() if wf else ""
            if unit in {"c", "degc", "celsius"}:
                t = t * 9.0 / 5.0 + 32.0
            out.append((float(i), t))
        return out

    def _redraw(self) -> None:
        limit = PUMP_TYPES[self.ptype.currentText()]
        vib = self._vib_magnitude()
        temps = self._temps()
        elapsed = self._elapsed_min()
        expected = self.exp_min.value()

        self.v_plot.clear()
        self.v_plot.setLabel("bottom", "Point index")
        self.v_plot.setLabel("left", "Magnitude (in/s rms)")
        if vib:
            self.v_plot.plot(
                [v[0] for v in vib], [v[1] for v in vib],
                pen=pg.mkPen(NAVY, width=2), symbol="o", symbolBrush=NAVY, symbolSize=8,
            )
        # HI limit line
        xs = [v[0] for v in vib] or [0, 1]
        self.v_plot.plot(
            [min(xs), max(xs)], [limit, limit],
            pen=pg.mkPen(RED, width=2, style=Qt.DashLine),
        )

        self._draw_fft(limit)

        self.t_plot.clear()
        self.t_plot.setLabel("bottom", "Point index")
        self.t_plot.setLabel("left", "Bearing temp (°F)")
        if temps:
            self.t_plot.plot(
                [t[0] for t in temps], [t[1] for t in temps],
                pen=pg.mkPen(TEAL, width=2), symbol="o", symbolBrush=TEAL, symbolSize=8,
            )
        txs = [t[0] for t in temps] or [0, 1]
        self.t_plot.plot(
            [min(txs), max(txs)], [TEMP_MAX_F, TEMP_MAX_F],
            pen=pg.mkPen(RED, width=2, style=Qt.DashLine),
        )

        vib_ok = all(v[1] <= limit for v in vib) if vib else None
        temp_ok = all(t[1] <= TEMP_MAX_F for t in temps) if temps else None
        time_ok = elapsed is not None and elapsed >= expected - 0.5

        fails = []
        if vib_ok is False:
            fails.append("vibration")
        if temp_ok is False:
            fails.append("temperature")
        if not time_ok:
            fails.append("run time")
        if not vib and not temps:
            self._program_result = "INCOMPLETE"
            verdict, color, bg = "INCOMPLETE  ·  no vibration or temperature data", "#8A6A12", "#F8E4C4"
        elif fails:
            self._program_result = "FAIL"
            verdict, color, bg = f"DOES NOT MEET  ·  {', '.join(fails)}", RED, "#F4D0CC"
        else:
            self._program_result = "MEETS"
            verdict, color, bg = "MEETS MECHANICAL INTENT", "#1B7A3A", "#DCEFE2"
        self.verdict.setText(verdict)
        self.verdict.setStyleSheet(
            f"font-size:20px; font-weight:700; color:{color}; padding:8px; "
            f"border-radius:8px; background:{bg};"
        )
        el_txt = f"{elapsed:.1f} min" if elapsed is not None else "unknown"
        self._program_details = (
            f"vibration limit {limit:.2f} in/s  ·  "
            f"run time {el_txt} vs expected {expected:.0f} min  ·  "
            f"temp max {TEMP_MAX_F:.0f} °F"
        )
        self.detail.setText(self._program_details)

    def _stamp(self) -> None:
        stamp = self.stamp.currentText()
        program = getattr(self, "_program_result", "")
        overridden = program == "FAIL" and stamp == "PASS"
        path, _ = QFileDialog.getSaveFileName(self, "Save mechanical PDF", "mech_run.pdf", "PDF (*.pdf)")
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
