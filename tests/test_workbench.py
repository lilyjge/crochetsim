"""Optional interaction tests using the offscreen Qt platform plugin."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEventLoop, QPoint, Qt, QTimer
from PySide6.QtGui import QTextCursor, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from crochetsim.workbench import Workbench

PATTERN = "part test flat\nchain 6\nrow 6 sc\nrow 6 sc\n"
LEFT = Qt.MouseButton.LeftButton


def _wait(predicate):
    # A real event loop releases the GIL while waiting for the solver thread.
    loop = QEventLoop()
    poll = QTimer()
    poll.timeout.connect(lambda: loop.quit() if predicate() else None)
    poll.start(15)
    deadline = QTimer(singleShot=True)
    deadline.timeout.connect(loop.quit)
    deadline.start(45000)
    loop.exec()
    assert predicate()


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    widget = Workbench(PATTERN)
    widget.show()
    app.processEvents()
    yield widget
    widget.editor.document().setModified(False)
    widget.close()
    app.processEvents()


def test_linked_editor_stitch_and_course_selection(window):
    QTest.mouseClick(window.run_button, LEFT)
    _wait(lambda: window.view.ids is not None)
    assert "Stitches 18" in window.report.toPlainText()
    assert "Converged" in window.report.toPlainText()
    assert window.course.count() == 4

    ids = window.view.ids
    y, x = np.argwhere(ids >= 6)[0]
    picked = int(ids[y, x])
    QTest.mouseClick(window.view, LEFT, pos=QPoint(int(x), int(y)))
    assert window.selected == (picked,)
    stitch = window.result.topology.stitches[picked]
    assert window.editor.textCursor().blockNumber() + 1 == stitch.line
    assert window.course.currentIndex() == stitch.course

    window.editor.setTextCursor(
        QTextCursor(window.editor.document().findBlockByNumber(1))
    )
    assert window.selected == tuple(range(6))
    window.course.activated.emit(3)
    assert window.selected == tuple(range(12, 18))
    assert window.editor.textCursor().blockNumber() == 3
    window.pitch.setValue(5.5)
    assert window.result is None and window.view.ids is None
    assert not window.selected


def test_camera_reuses_geometry_and_modes_reuse_equilibrium(window):
    window.run()
    _wait(lambda: window.view.ids is not None)
    view, result, scene = window.view, window.result, window.scene
    start = view.rect().center()
    end = start + QPoint(65, -25)
    QTest.mousePress(view, LEFT, pos=start)
    QTest.mouseMove(view, end)
    QTest.mouseRelease(view, LEFT, pos=end)
    assert view.azimuth != 45 and not window.selected
    wheel = QWheelEvent(
        start,
        view.mapToGlobal(start),
        QPoint(),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.ScrollUpdate,
        False,
    )
    QApplication.sendEvent(view, wheel)
    assert view.zoom > 1
    _wait(lambda: not window.timer.isActive())
    assert window.scene is scene
    view.reset()
    assert view.zoom == 1 and view.azimuth == 45
    for index in range(1, window.mode.count()):
        window.mode.setCurrentIndex(index)
        _wait(lambda: not window.timer.isActive())
        assert window.scene.mode == window.mode.currentData()
        assert window.result is result
        assert (view.ids >= 0).any()


def test_bad_edit_removes_stale_result_and_shows_source_error(window):
    window.run()
    _wait(lambda: window.view.ids is not None)
    window.editor.setPlainText("part test flat\nchain 5\nrow 7 sc")
    assert window.view.ids is None and window.result is None
    window.run()
    _wait(lambda: window.worker is None)
    assert "PatternError" in window.report.toPlainText()
    assert window.editor.textCursor().blockNumber() == 2
    assert window.result is None
    assert window.run_button.isEnabled()


def test_fill_input_and_report(window):
    from pathlib import Path

    window.editor.setPlainText(
        (Path(__file__).parents[1] / "examples/sewn.crochet").read_text()
    )
    window.fill.setText("body=65, head=95")
    window.run()
    _wait(lambda: window.worker is None)
    assert "bulk pressure" in window.report.toPlainText()
    assert set(window.result.diagnostics.fill_volumes) == {"head", "body"}
    window.fill.clear()
    assert window.result is None
