"""
The spatial relations window of the Analysis tab: the viewer of the
positions of every population and the tests of attraction against shifted
tracks, on a synthetic experiment whose effectors are drawn to the targets.
"""

import logging
import os
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from celldetective.utils.synthetic_interactions import simulate_interactions
from tests import test_interactions as ti
from tests.gui.test_analysis_process import run_inline

SHAPE = (320, 320)


@pytest.fixture(autouse=True)
def quiet():
    logging.disable(logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
    logging.disable(logging.NOTSET)


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    sim = simulate_interactions(shape=SHAPE, n_frames=40, n_targets=16, n_effectors=16, seed=0,
                                contact_durations=(4, 12), capture=True)
    pos = ti.write_position(tmp_path_factory.mktemp("spatial") / "Exp", sim)
    return os.path.dirname(os.path.dirname(os.path.dirname(pos))) + os.sep


def selection(indices):
    return SimpleNamespace(getSelectedIndices=lambda: indices)


@pytest.fixture
def window(qtbot, experiment):
    from celldetective.gui.spatial_ui import ConfigSpatial

    control = SimpleNamespace(populations=["targets", "effectors"], well_list=selection([0]),
                              position_list=selection([0]))
    w = ConfigSpatial(SimpleNamespace(exp_dir=experiment, parent_window=control))
    qtbot.addWidget(w)
    shown = {"tables": [], "figures": []}
    # In this process, but through pickles as the real one: its start is slow.
    w.run_analysis = run_inline
    w.show_table = lambda df, title: shown["tables"].append((title, df))
    w.show_figure = lambda fig, title: shown["figures"].append((title, fig))
    return w, shown


def test_window_offers_the_populations_with_positions(window):
    w, _ = window
    assert list(w.cols_per_pop) == ["targets", "effectors"]
    assert (w.reference_cb.currentText(), w.moving_cb.currentText()) == ("targets", "effectors")
    # The sum of the radii, from the mask areas.
    assert 10 < w.contact_sb.value() < 40


def test_window_runs_every_analysis(window):
    w, shown = window
    for check in w.analyses.values():
        check.setChecked(True)
    w.shifts_sb.setValue(19)
    w.run()
    titles = [t for t, _ in shown["tables"]]
    assert len(titles) == len(w.analyses) == len(shown["figures"])
    tables = dict(shown["tables"])
    pairs = tables["Pair correlation: effectors to targets"]
    assert {"distance", "ratio", "ratio_low", "ratio_high"} <= set(pairs.columns)
    assert len(tables["Population distance: effectors to targets"]) == 40


def test_window_runs_by_time_window(window):
    w, shown = window
    w.analyses["nearest distances"].setChecked(True)
    w.windows_sb.setValue(2)
    w.shifts_sb.setValue(9)
    w.run()
    for _, table in shown["tables"]:
        assert table["window_start"].nunique() == 2


def test_window_splits_by_well(window):
    w, shown = window
    assert w.split_cb.findText("well") >= 0
    w.split_cb.setCurrentText("well")
    w.analyses["population distance"].setChecked(True)
    w.shifts_sb.setValue(9)
    w.run()
    assert len(shown["tables"]) == 3
    for title, table in shown["tables"]:
        assert title.endswith(", per well")
        assert table["condition"].nunique() == 1


def test_window_refuses_one_population_twice(window, monkeypatch):
    w, shown = window
    said = []
    monkeypatch.setattr("celldetective.gui.spatial_ui.generic_message", said.append)
    w.moving_cb.setCurrentText("targets")
    w.run()
    assert said and not shown["tables"]


def test_a_failed_analysis_does_not_lose_the_others(window, monkeypatch):
    from celldetective import attraction

    def broken(*args, **kwargs):
        raise ValueError("no luck")

    w, shown = window
    said = []
    monkeypatch.setattr("celldetective.gui.spatial_ui.generic_message", said.append)
    monkeypatch.setattr(attraction, "arrival_test", broken)
    w.shifts_sb.setValue(9)
    w.run()
    assert [t for t, _ in shown["tables"]] == ["Pair correlation: effectors to targets"]
    assert len(said) == 1 and "Arrivals: no luck" in said[0]


def test_window_runs_in_a_process(window):
    """The analysis as the user runs it: same result as in this process."""
    from celldetective.gui.gui_utils import ResultWindows

    w, shown = window
    w.shifts_sb.setValue(9)
    w.run()
    w.run_analysis = lambda *args, **options: ResultWindows.run_analysis(w, *args, **options)
    w.run()
    here, there = shown["tables"][:2], shown["tables"][2:]
    assert [t for t, _ in there] == [t for t, _ in here]
    for (_, a), (_, b) in zip(here, there):
        pd.testing.assert_frame_equal(a, b)


def test_viewer_moves_through_the_frames(qtbot, experiment):
    from celldetective.gui.spatial_ui import PositionViewer
    from celldetective.utils.data_loaders import load_experiment_tables

    tables = {p: load_experiment_tables(experiment, population=p) for p in ("targets", "effectors")}
    viewer = PositionViewer(tables, SHAPE)
    qtbot.addWidget(viewer)
    assert (viewer.slider.minimum(), viewer.slider.maximum()) == (0, 39)
    viewer.slider.setValue(10)
    for population, table in tables.items():
        shown = viewer.scatters[population].get_offsets()
        assert len(shown) == (table["FRAME"] == 10).sum()
    viewer.trail_sb.setValue(5)
    assert len(viewer.trails["effectors"].get_segments()) > 0
    assert np.allclose(viewer.ax.get_xlim(), (0, SHAPE[1]))


def test_viewer_keeps_only_what_it_draws(qtbot, experiment):
    from celldetective.gui.spatial_ui import PositionViewer
    from celldetective.utils.data_loaders import load_experiment_tables

    tables = {p: load_experiment_tables(experiment, population=p) for p in ("targets", "effectors")}
    viewer = PositionViewer(tables, SHAPE)
    qtbot.addWidget(viewer)
    for table in viewer.tables.values():
        assert set(table.columns) == {"position", "TRACK_ID", "FRAME", "POSITION_X", "POSITION_Y"}


def test_viewer_trails_follow_each_track_in_time(qtbot):
    from celldetective.gui.spatial_ui import PositionViewer

    # Shuffled rows, two tracks, a track of one row in the window and a row with no track.
    table = pd.DataFrame({
        "TRACK_ID": [2, 1, 1, 2, 1, 3, np.nan],
        "FRAME": [1, 2, 0, 0, 1, 2, 2],
        "POSITION_X": [20.0, 2.0, 0.0, 10.0, 1.0, 50.0, 60.0],
        "POSITION_Y": [0.0] * 7,
    })
    viewer = PositionViewer({"cells": table}, SHAPE)
    qtbot.addWidget(viewer)
    viewer.slider.setValue(2)
    viewer.trail_sb.setValue(2)
    paths = [segment[:, 0].tolist() for segment in viewer.trails["cells"].get_segments()]
    assert paths == [[0.0, 1.0, 2.0], [10.0, 20.0]]
    assert len(viewer.scatters["cells"].get_offsets()) == 3


def test_resizing_keeps_a_constrained_layout(qtbot):
    import matplotlib.pyplot as plt
    from matplotlib.layout_engine import ConstrainedLayoutEngine

    from celldetective.gui.base.figure_canvas import FigureCanvas

    fig, _ = plt.subplots(layout="constrained")
    canvas = FigureCanvas(fig, title="constrained")
    qtbot.addWidget(canvas)
    canvas.show()
    canvas.resize(canvas.width() + 50, canvas.height() + 50)
    qtbot.wait(50)
    assert isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine)


def test_closed_result_window_is_released(qtbot, window):
    from PyQt5.QtCore import QCoreApplication, QEvent
    from PyQt5.QtWidgets import QWidget

    w, _ = window
    result = QWidget()
    w._keep(result)
    assert w.windows == [result]
    result.deleteLater()
    QCoreApplication.sendPostedEvents(result, QEvent.DeferredDelete)
    assert w.windows == []
