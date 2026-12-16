"""Optional Qt workbench. Every view uses the same offscreen renderer."""

from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QFontDatabase, QImage, QPixmap, QTextCursor, QTextFormat
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .language import PatternError, compile
from .mesh import Material
from .rendering import Camera, build_scene, render_scene
from .solve import Loads, simulate

SAMPLE = """part bowl spiral
mr 6
round 6 inc
round (sc inc)*6
round (2 sc inc)*6
round (5 sc inc)*4
round (6 sc inc)*4
round (7 sc inc)*4
round 36 sc
round 36 sc
finish
"""

LEGENDS = {
    "graph": "Blue follows working order · Brown links parents · Red marks seams",
    "strain": "Peak |E₁₁, E₂₂, 2E₁₂| per face · Blue 0 · Gold 0.125 · Red ≥ 0.25",
    "bend": "Largest adjacent hinge angle · Blue 0° · Gold 30° · Red ≥ 60°",
}


class _Solve(QThread):
    """Do not block the editor's event loop during initialization or solving."""

    def __init__(self, source, material, fill="", surface_mm=0.0):
        super().__init__()
        self.source = source
        self.material = material
        self.fill = fill
        self.surface_mm = surface_mm

    def run(self):
        try:
            volumes = {}
            for entry in self.fill.replace(",", " ").split():
                name, _, ml = entry.partition("=")
                if not name or not ml or name in volumes:
                    raise ValueError("Enter each part once, e.g. body=65 head=95")
                volumes[name] = float(ml) * 1e-6
            self.outcome = simulate(
                compile(self.source),
                material=self.material,
                loads=Loads(fiberfill=volumes, surface_distance=self.surface_mm * 1e-3),
            )
        except Exception as error:  # noqa: BLE001 - return all worker errors to the UI
            self.outcome = error


class _Viewport(QLabel):
    changed = Signal()
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setScaledContents(True)
        self.ids = self.press = None
        self.drag = False
        self.reset()

    def reset(self):
        self.azimuth, self.elevation, self.zoom = 45.0, 25.0, 1.0
        self.changed.emit()

    def draw(self, scene):
        # A smaller raster during orbit gives responsive feedback on large pieces.
        scale = 0.6 if self.drag else 1.0
        camera = Camera(
            azimuth=self.azimuth,
            elevation=self.elevation,
            zoom=self.zoom,
            width=int(self.width() * scale),
            height=int(self.height() * scale),
        )
        frame = render_scene(scene, camera=camera)
        rgb = frame.rgb
        image = QImage(
            rgb.data,
            rgb.shape[1],
            rgb.shape[0],
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        )
        self.setPixmap(QPixmap.fromImage(image))
        self.ids = frame.ids

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.changed.emit()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.press = event.position()
            self.start = self.azimuth, self.elevation
            self.drag = False

    def mouseMoveEvent(self, event):
        if self.press is None:
            return
        delta = event.position() - self.press
        if self.drag or delta.manhattanLength() >= QApplication.startDragDistance():
            self.drag = True
            self.azimuth = (self.start[0] + 0.5 * delta.x()) % 360
            self.elevation = min(89.0, max(-89.0, self.start[1] - 0.5 * delta.y()))
            self.changed.emit()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.press is None:
            return
        self.press = None
        if self.drag:
            self.drag = False
            self.changed.emit()
        elif self.ids is not None:
            h, w = self.ids.shape
            p = event.position()
            if 0 <= p.x() < self.width() and 0 <= p.y() < self.height():
                self.picked.emit(
                    int(
                        self.ids[
                            int(p.y() * h / self.height()),
                            int(p.x() * w / self.width()),
                        ]
                    )
                )

    def wheelEvent(self, event):
        self.zoom = min(
            6.0, max(0.2, self.zoom * 1.15 ** (event.angleDelta().y() / 120))
        )
        self.changed.emit()
        event.accept()


class Workbench(QWidget):
    def __init__(self, source=SAMPLE):
        super().__init__()
        self.setWindowTitle("Crochet simulator")
        self.resize(1080, 720)
        self.result = self.worker = None
        self.selected = ()
        self.timer = QTimer(self, singleShot=True, interval=33)
        self.timer.timeout.connect(self._draw)

        split = QSplitter()
        split.setChildrenCollapsible(False)
        root = QHBoxLayout(self)
        root.addWidget(split)
        self.inputs = QWidget()
        split.addWidget(self.inputs)
        left = QVBoxLayout(self.inputs)
        actions = QHBoxLayout()
        left.addLayout(actions)
        actions.addWidget(QLabel("Pattern"))
        actions.addStretch()
        for label, action in (("Open…", self._open), ("Save as…", self._save)):
            button = QPushButton(label)
            button.clicked.connect(action)
            actions.addWidget(button)
        self.editor = QPlainTextEdit(source)
        self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.editor.setFont(
            QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        )
        left.addWidget(self.editor)
        form = QFormLayout()
        left.addLayout(form)
        material = Material()

        def control(label, value, step, minimum):
            spin = QDoubleSpinBox()
            spin.setRange(minimum, 100000)
            spin.setSingleStep(step)
            spin.setValue(value)
            spin.valueChanged.connect(self._invalidate)
            form.addRow(label, spin)
            return spin

        self.pitch = control("Stitch width (mm)", material.width * 1000, 0.25, 0.01)
        self.height_mm = control("Row height (mm)", material.height * 1000, 0.25, 0.01)
        self.bending = control("Bending (µN·m)", material.bending * 1e6, 5, 0)
        self.surface = control("Surface clearance (mm)", 0, 0.1, 0)
        self.fill = QLineEdit()
        self.fill.setPlaceholderText("body=65 head=95")
        self.fill.setToolTip(
            "Free fiber volume in mL per cinched or fully sewn part. Leave empty to disable."
        )
        self.fill.textChanged.connect(self._invalidate)
        form.addRow("Fiberfill (mL)", self.fill)
        self.run_button = QPushButton("Run")
        self.run_button.setShortcut("Ctrl+Return")
        self.run_button.clicked.connect(self.run)
        left.addWidget(self.run_button)

        right = QWidget()
        split.addWidget(right)
        split.setSizes([340, 740])
        display = QVBoxLayout(right)
        toolbar = QHBoxLayout()
        display.addLayout(toolbar)
        self.mode = QComboBox()
        for mode in ("yarn", "mesh", "graph", "strain", "bend"):
            self.mode.addItem(mode.title(), mode)
        toolbar.addWidget(self.mode)
        self.course = QComboBox()
        self.course.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.course.setMinimumContentsLength(16)
        toolbar.addWidget(self.course, 1)
        self.view = _Viewport()
        reset = QPushButton("Reset camera")
        reset.clicked.connect(self.view.reset)
        toolbar.addWidget(reset)
        display.addWidget(self.view, 1)
        self.legend = QLabel()
        self.legend.setWordWrap(True)
        self.legend.hide()
        display.addWidget(self.legend)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        display.addWidget(self.detail)
        self.report = QPlainTextEdit(readOnly=True)
        self.report.setFixedHeight(self.report.fontMetrics().lineSpacing() * 5 + 16)
        display.addWidget(self.report)

        self.editor.textChanged.connect(self._invalidate)
        self.editor.cursorPositionChanged.connect(self._source_cursor)
        self.course.activated.connect(self._course)
        self.mode.currentIndexChanged.connect(self._schedule)
        self.view.changed.connect(self._schedule)
        self.view.picked.connect(self._pick)
        self._invalidate()

    def _invalidate(self):
        self.timer.stop()
        self.result = self.view.ids = self.scene = None
        self.legend.hide()
        self.selected = ()
        self.course.clear()
        self.course.addItem("All courses")
        self.editor.setExtraSelections([])
        self.view.setText("Run to preview the pattern")
        self.detail.setText(
            "Drag to orbit · Scroll to zoom · Click a stitch to inspect"
        )
        self.report.clear()

    def run(self):
        if self.worker is not None:
            return
        self._invalidate()
        material = Material(
            width=self.pitch.value() / 1000,
            height=self.height_mm.value() / 1000,
            bending=self.bending.value() / 1e6,
        )
        self.view.setText("Solving…")
        self.inputs.setEnabled(False)
        self.worker = _Solve(
            self.editor.toPlainText(), material, self.fill.text(), self.surface.value()
        )
        self.worker.finished.connect(self._complete)
        self.worker.start()

    def _complete(self):
        outcome = self.worker.outcome
        self.worker.deleteLater()
        self.worker = None
        self.inputs.setEnabled(True)
        if isinstance(outcome, Exception):
            if isinstance(outcome, PatternError):
                self._highlight(outcome.issue.line, outcome.issue.column)
            self.view.setText("Review the diagnostic below")
            self.report.setPlainText(f"{type(outcome).__name__} — {outcome}")
            return
        self.result = outcome
        top, d = outcome.topology, outcome.diagnostics
        self.lines = {}
        for part in top.parts:
            for course in part.courses:
                self.lines[course.line] = self.course.count()
                self.course.addItem(
                    f"{part.name} · {course.index} · {len(course.ids)} sts", course
                )
        state = "Converged" if d.converged else "Not converged"
        self.report.setPlainText(
            "\n".join(
                [
                    f"Parts {len(top.parts)} · Courses {len(self.lines)} · Stitches {len(top.stitches)}",
                    f"{state} · {d.iterations} iterations · max residual {d.max_residual:.3g} N",
                    (
                        f"Stretch {d.energies['stretch']:.3g} J · bend {d.energies['bend']:.3g} J · "
                        f"max seam gap {d.seam_gaps.max(initial=0) * 1000:.3g} mm"
                    ),
                    *(
                        f"{key} · {vol * 1e6:.2f} mL · bulk pressure {d.fill_pressures[key]:.2f} Pa"
                        for key, vol in d.fill_volumes.items()
                    ),
                    *d.warnings,
                ]
            )
        )
        self._schedule()

    def _schedule(self):
        if self.result is not None and not self.timer.isActive():
            self.timer.start()

    def _draw(self):
        try:
            key = self.mode.currentData(), self.selected
            if self.scene is None or key != self.scene_key:
                self.scene = build_scene(
                    self.result, mode=key[0], selected=self.selected
                )
                self.scene_key = key
                self.legend.setText(LEGENDS.get(key[0], ""))
                self.legend.setVisible(bool(self.legend.text()))
            self.view.draw(self.scene)
        except (ValueError, RuntimeError, ArithmeticError, MemoryError) as error:
            self.view.ids = None
            self.view.setText("Rendering failed")
            self.report.appendPlainText(f"{type(error).__name__} — {error}")

    def _highlight(self, line, column=1):
        block = self.editor.document().findBlockByNumber(line - 1)
        cursor = QTextCursor(block)
        cursor.setPosition(block.position() + min(column - 1, len(block.text())))
        selection = QTextEdit.ExtraSelection()
        selection.cursor = cursor
        color = self.palette().highlight().color()
        color.setAlpha(55)
        selection.format.setBackground(color)
        selection.format.setProperty(QTextFormat.Property.FullWidthSelection, True)
        with QSignalBlocker(self.editor):
            self.editor.setTextCursor(cursor)
            self.editor.setExtraSelections([selection])
            self.editor.ensureCursorVisible()

    def _source_cursor(self):
        if self.result is None:
            return
        line = self.editor.textCursor().blockNumber() + 1
        self.editor.setExtraSelections([])
        self._course(self.lines.get(line, 0), jump=False)
        for seam in self.result.topology.seams:
            if seam.line == line:
                self.selected = tuple(sid for pair in seam.pairs for sid in pair)
                self.detail.setText(f"Line {line} · {len(seam.pairs)} sewn pairs")
                break

    def _course(self, index, jump=True):
        self.course.setCurrentIndex(index)
        course = self.course.currentData()
        if course is None:
            self.editor.setExtraSelections([])
            self.selected = ()
            self.detail.setText(
                "Drag to orbit · Scroll to zoom · Click a stitch to inspect"
            )
        else:
            if jump:
                self._highlight(course.line)
            self.selected = course.ids
            self.detail.setText(
                f"Line {course.line} · {course.kind} · {len(course.ids)} stitches"
            )
        self._schedule()

    def _pick(self, sid):
        if sid < 0:
            self._course(0)
            return
        stitch = self.result.topology.stitches[sid]
        self.course.setCurrentIndex(self.lines[stitch.line])
        self._highlight(stitch.line, stitch.column)
        self.selected = (sid,)
        xyz = ", ".join(f"{v * 1000:.2f}" for v in self.result.anchors[sid])
        self.detail.setText(
            f"{stitch.part}[{stitch.course},{stitch.index}] · {stitch.kind} · line {stitch.line} · "
            f"ID {sid} · parents {stitch.parents or 'none'} · position ({xyz}) mm"
        )
        self._schedule()

    def _discard(self):
        return (
            not self.editor.document().isModified()
            or QMessageBox.question(
                self, "Unsaved edits", "Discard your unsaved pattern edits?"
            )
            == QMessageBox.StandardButton.Yes
        )

    def _open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open pattern")
        if path and self._discard():
            try:
                self.editor.setPlainText(Path(path).read_text(encoding="utf-8"))
            except (OSError, UnicodeError) as error:
                QMessageBox.warning(self, "Could not open pattern", str(error))

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save pattern", "pattern.crochet")
        if path:
            try:
                Path(path).write_text(self.editor.toPlainText(), encoding="utf-8")
                self.editor.document().setModified(False)
            except OSError as error:
                QMessageBox.warning(self, "Could not save pattern", str(error))

    def closeEvent(self, event):
        if not self._discard():
            event.ignore()
        elif self.worker is not None:
            self.worker.wait()


def main(path=None):
    app = QApplication.instance() or QApplication([])
    window = Workbench(Path(path).read_text(encoding="utf-8") if path else SAMPLE)
    window.show()
    window.run()
    return app.exec()
