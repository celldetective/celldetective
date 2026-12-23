import ast
import math
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtWidgets import QComboBox

import celldetective
from celldetective.gui.base.utils import disconnect_slots, safe_slider_range


def test_disconnecting_a_signal_keeps_the_others(qtbot):
    combo = QComboBox()
    qtbot.addWidget(combo)
    changed = []
    combo.currentIndexChanged.connect(changed.append)
    # Qt has its own slots there, to forget the widget once it is freed.
    receivers = combo.receivers(combo.destroyed)

    disconnect_slots(combo.currentIndexChanged)
    disconnect_slots(combo.currentIndexChanged)  # nothing left: no error

    assert receivers > 0
    assert combo.receivers(combo.destroyed) == receivers
    combo.addItems(["a", "b"])
    assert changed == []


def test_no_widget_is_disconnected_from_everything():
    """
    ``widget.disconnect()`` also cuts what Qt connected, and Windows then reads the
    widget once it is freed. Only a signal may be disconnected (``disconnect_slots``).
    """

    widgets = ("_cb", "_btn", "_le", "_sb", "_slider", "_list", "_action", "combo", "button", "widget")
    found = []
    package = Path(celldetective.__file__).parent
    for path in package.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and not node.args and isinstance(node.func, ast.Attribute)):
                continue
            target = node.func.value
            if node.func.attr != "disconnect":
                continue
            if isinstance(target, ast.Subscript):  # e.g. self.features_cb[i]
                target = target.value
            name = getattr(target, "attr", getattr(target, "id", ""))
            if name.endswith(widgets):
                found.append(f"{path.relative_to(package)}:{node.lineno}")
    assert found == []


@pytest.mark.parametrize(
    "lower, upper, expected",
    [
        (0.0, 10.0, (0.0, 10.0)),
        (5.0, 5.0, (5.0, 6.0)),
        (0, 0, (0.0, 1.0)),
        (8.0, 2.0, (8.0, 9.0)),
        (np.nan, np.nan, (0.0, 1.0)),
        (3.0, np.inf, (3.0, 4.0)),
        (np.float32(1.5), np.uint16(4), (1.5, 4.0)),
    ],
)
def test_safe_slider_range(lower, upper, expected):
    result = safe_slider_range(lower, upper)
    assert result == pytest.approx(expected)
    assert all(isinstance(v, float) and math.isfinite(v) for v in result)
    assert result[1] > result[0]
