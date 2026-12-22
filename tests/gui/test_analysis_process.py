"""
The analyses of the Analysis tab run in their own process, behind a progress
window: the interface stays responsive, and the user can cancel.
"""

import pickle
import time

import pytest
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QMessageBox, QPushButton

from celldetective.gui.gui_utils import ResultWindows
from celldetective.processes.analyses import _run_stages


def run_inline(analysis, title, **options):
    """`ResultWindows.run_analysis` without the process nor its window."""
    options = pickle.loads(pickle.dumps(options))
    return pickle.loads(pickle.dumps(analysis(report=lambda fraction, status=None: None, **options)))


# Module-level, for the process to import them.
def slow_square(x, seconds, report):
    for i in range(10):
        report(i / 10, "Squaring...")
        time.sleep(seconds / 10)
    return x**2


def failing(report):
    raise ValueError("no table for the selection")


@pytest.fixture
def launcher(qtbot):
    return ResultWindows()


def test_the_interface_stays_responsive(launcher):
    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(launcher.job.progress_bar.value()))
    timer.start(20)
    assert launcher.run_analysis(slow_square, "Square", x=3, seconds=1) == 9
    timer.stop()
    # The event loop went on during the second of the analysis, and saw it advance.
    assert len(ticks) > 20
    assert ticks == sorted(ticks) and max(ticks) >= 50


def test_cancel_stops_the_process(launcher):
    def cancel():
        if launcher.job.progress_bar.value() > 0:
            timer.stop()
            button = next(b for b in launcher.job.findChildren(QPushButton) if b.text() == "Cancel")
            button.click()

    timer = QTimer()
    timer.timeout.connect(cancel)
    timer.start(20)
    t0 = time.time()
    assert launcher.run_analysis(slow_square, "Square", x=3, seconds=300) is None
    assert time.time() - t0 < 100
    process = launcher.job._GenericProgressWindow__runner._Runner__process
    process.join(10)
    assert not process.is_alive()


def test_a_failure_is_reported(launcher, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "exec_", lambda box: said.append(box.informativeText()))
    assert launcher.run_analysis(failing, "Failing") is None
    assert said == ["no table for the selection"]


def test_the_progress_covers_the_stages_by_weight():
    fractions = []

    def stage(progress):
        progress(1, 2)
        progress(2, 2)

    def broken(progress):
        raise ValueError("no luck")

    errors = _run_stages({"first": (1, stage), "second": (1, broken), "third": (2, stage)},
                         lambda fraction, status=None: fractions.append(fraction))
    assert errors == ["Second: no luck"]
    assert fractions == [0, 0.125, 0.25, 0.25, 0.5, 0.75, 1]
