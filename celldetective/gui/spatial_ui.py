"""
Where the cells of two populations are relative to each other, from their
positions alone: a viewer of the positions of every population, frame by
frame, and the tests of :mod:`celldetective.attraction` against effectors
made blind to the targets by shifting their tracks.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from celldetective import get_logger
from celldetective.gui.base.components import CelldetectiveWidget, QHSeperationLine, generic_message
from celldetective.gui.base.figure_canvas import FigureCanvas
from celldetective.gui.base.styles import CELLDETECTIVE_BLUE, DANGER_COLOR, MUTED_INK
from celldetective.gui.base.utils import center_window
from celldetective.gui.base.sliders import QLabeledSlider
from celldetective.gui.gui_utils import ResultWindows, SelectedTables, labeled_row, path_name, style_axes
from celldetective.hazard import condition_covariates
from celldetective.utils.data_cleaning import extract_cols_from_table_list

logger = get_logger(__name__)

# One color per population, the first two those of the reference and the
# moving population of the tests.
_COLORS = [CELLDETECTIVE_BLUE, DANGER_COLOR, "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
_NULL = "#d9d9d9"
_XY = ["POSITION_X", "POSITION_Y"]


def _windows(result: pd.DataFrame) -> List[Optional[tuple]]:
    """The time windows of a result, ``[None]`` for the whole movie."""
    if "window_start" not in result.columns:
        return [None]
    return list(dict.fromkeys(zip(result["window_start"], result["window_end"])))


def _in_window(result: pd.DataFrame, window: Optional[tuple]) -> pd.DataFrame:
    if window is None:
        return result
    return result[(result["window_start"] == window[0]) & (result["window_end"] == window[1])]


def _conditions(result: pd.DataFrame) -> list:
    """The conditions of a result split by :func:`~celldetective.attraction.per_condition`, ``[None]`` if not."""
    return list(dict.fromkeys(result["condition"])) if "condition" in result.columns else [None]


def _of(result: pd.DataFrame, condition) -> pd.DataFrame:
    return result if condition is None else result[result["condition"] == condition]


def _panels(result: pd.DataFrame, width: float, height: float, title: str, condition_name: Optional[str]):
    """One panel per condition, sharing their axes, the title above them all."""
    import matplotlib.pyplot as plt

    conditions = _conditions(result)
    fig, axes = plt.subplots(1, len(conditions), figsize=(width * len(conditions), height), layout="constrained",
                             sharex=True, sharey=True, squeeze=False)
    for ax, condition in zip(axes[0], conditions):
        if condition is not None:
            ax.set_title(f"{condition_name} = {condition}" if condition_name else str(condition), fontsize=9)
        style_axes(ax)
    fig.suptitle(title, fontsize=9, x=0.02, ha="left")
    return fig, list(zip(axes[0], conditions))


def _middle(result: pd.DataFrame) -> np.ndarray:
    """The middle frame of each time window."""
    return (result["window_start"].to_numpy(dtype=float) + result["window_end"].to_numpy(dtype=float) - 1) / 2


def curve_plot(result: pd.DataFrame, value: str, low: str, high: str, null: Optional[str], ylabel: str,
               title: str, reference: Optional[float] = None, condition_name: Optional[str] = None):
    """A curve against the distance with the band of the shifted tracks
    (``low`` to ``high``, its mean ``null`` dashed), one curve per time
    window coloured from early to late, the band only drawn for a single
    window; one panel per condition, each with its own band."""
    import matplotlib.pyplot as plt

    windows = _windows(result)
    single = len(windows) == 1
    colors = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(windows)))
    fig, panels = _panels(result, 4.6, 3.4, title, condition_name)
    for ax, condition in panels:
        for window, color in zip(windows, colors):
            mine = _in_window(_of(result, condition), window)
            if single and low in mine.columns:
                ax.fill_between(mine["distance"], mine[low], mine[high], color=_NULL, lw=0, label="chance (95%)")
                if null:
                    ax.plot(mine["distance"], mine[null], color=MUTED_INK, lw=1, ls="--")
            label = "observed" if single else f"frames {window[0]}-{window[1] - 1}"
            ax.plot(mine["distance"], mine[value], "o-", color=CELLDETECTIVE_BLUE if single else color, ms=4,
                    lw=2, label=label)
        if reference is not None:
            ax.axhline(reference, color=MUTED_INK, lw=1)
        ax.set_xlabel("distance [px]")
    panels[0][0].set_ylabel(ylabel)
    panels[0][0].legend(fontsize=8, frameon=False)
    return fig


def nearest_distance_plot(result: pd.DataFrame, condition_name: Optional[str] = None):
    return curve_plot(result, "fraction", "null_low", "null_high", "null", "fraction of the moving cells",
                      "Within each distance of the nearest reference cell", condition_name=condition_name)


def pair_correlation_plot(result: pd.DataFrame, condition_name: Optional[str] = None):
    return curve_plot(result, "ratio", "ratio_low", "ratio_high", None, "pairs relative to chance, g(r)",
                      "Pairs at each distance, relative to blind cells", reference=1.0,
                      condition_name=condition_name)


def approach_plot(result: pd.DataFrame, condition_name: Optional[str] = None):
    return curve_plot(result, "mean_cos", "null_low", "null_high", "null_cos",
                      "mean cosine to the nearest\nreference cell", "Heading of the free moving cells",
                      reference=0.0, condition_name=condition_name)


def population_distance_plot(result: pd.DataFrame, condition_name: Optional[str] = None):
    """The sliced Wasserstein distance between the populations against
    time, with the band of the shifted tracks; one panel per condition."""
    fig, panels = _panels(result, 4.8, 3.2, "Distance between the two populations as wholes", condition_name)
    for ax, condition in panels:
        mine = _of(result, condition)
        x = mine["frame"].to_numpy(dtype=float) if "frame" in mine.columns else _middle(mine)
        if "null_low" in mine.columns:
            ax.fill_between(x, mine["null_low"], mine["null_high"], color=_NULL, lw=0, label="chance (95%)")
            ax.plot(x, mine["null"], color=MUTED_INK, lw=1, ls="--")
        ax.plot(x, mine["distance"], color=CELLDETECTIVE_BLUE, lw=2, label="observed")
        ax.set_xlabel("frame")
    panels[0][0].set_ylabel("sliced Wasserstein\ndistance [px]")
    panels[0][0].legend(fontsize=8, frameon=False)
    return fig


def _split_pooled(result: pd.DataFrame):
    """The rows of the positions and the pooled rows of an arrival test."""
    keys = [c for c in ("well", "position") if c in result.columns]
    if not keys:
        return result.iloc[:0], result, None
    pooled = result[keys[-1]] == "all"
    return result[~pooled], result[pooled], keys[-1]


def arrival_plot(result: pd.DataFrame, condition_name: Optional[str] = None):
    """The arrival rate relative to blind cells, with the band of the
    shifted tracks. Over the whole movie, the ratio of each position (the
    replicates) and the pooled one, side by side for the conditions; with
    time windows, the pooled ratio against time, one panel per condition."""
    import matplotlib.pyplot as plt

    title = "Arrivals in contact per free step"
    ylabel = "arrival rate relative\nto blind cells"
    if "window_start" in result.columns:
        fig, panels = _panels(result, 4.6, 3.2, title, condition_name)
        for ax, condition in panels:
            _, pooled, _ = _split_pooled(_of(result, condition))
            ax.fill_between(_middle(pooled), pooled["ratio_low"], pooled["ratio_high"], color=_NULL, lw=0,
                            label="chance (95%)")
            ax.plot(_middle(pooled), pooled["ratio"], "o-", color=CELLDETECTIVE_BLUE, ms=6, lw=2, label="observed")
            ax.axhline(1, color=MUTED_INK, lw=1)
            ax.set_xlabel("frame")
        panels[0][0].set_ylabel(ylabel)
        panels[0][0].legend(fontsize=8, frameon=False)
        return fig

    conditions = _conditions(result)
    fig, ax = plt.subplots(figsize=(max(4.6, 1.4 * len(conditions) + 1.5), 3.2), layout="constrained")
    for i, condition in enumerate(conditions):
        positions, pooled, key = _split_pooled(_of(result, condition))
        first = i == 0
        ax.fill_between([i - 0.4, i + 0.4], pooled["ratio_low"].iloc[0], pooled["ratio_high"].iloc[0], color=_NULL, lw=0,
                        label="chance, pooled (95%)" if first else None)
        spread = np.linspace(-0.25, 0.25, len(positions)) if len(positions) > 1 else np.zeros(len(positions))
        ax.plot(i + spread, positions["ratio"], "o", color=CELLDETECTIVE_BLUE, ms=7, alpha=0.8,
                label="positions" if first else None)
        ax.plot([i - 0.35, i + 0.35], [pooled["ratio"].iloc[0]] * 2, color=CELLDETECTIVE_BLUE, lw=2,
                label="pooled" if first else None)
    if conditions != [None]:
        ax.set_xticks(range(len(conditions)), [str(c) for c in conditions], fontsize=8)
        ax.set_xlabel(condition_name or "condition")
    elif len(positions):
        ax.set_xticks(spread, [path_name(p) for p in positions[key]], fontsize=8,
                      rotation=30 if len(positions) > 4 else 0)
    else:
        ax.set_xticks([])
    ax.axhline(1, color=MUTED_INK, lw=1)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9, loc="left")
    ax.legend(fontsize=8, frameon=False)
    style_axes(ax)
    return fig


class PositionViewer(FigureCanvas):
    """The positions of every population on one plane, frame by frame, one
    color each, with an optional trail of the last frames."""

    def __init__(self, tables: Dict[str, pd.DataFrame], shape: Optional[tuple] = None):
        import matplotlib.pyplot as plt

        fig, self.ax = plt.subplots(figsize=(6, 6), layout="constrained")
        super().__init__(fig, title="Positions of the populations", interactive=True)
        tables = {p: t for p, t in tables.items() if not t.empty}
        self.shape = shape
        keys = [c for c in ("well", "position") if all(c in t.columns for t in tables.values())]
        self.key = keys[-1] if keys else None
        # Only what is drawn stays in memory, in the order of the trails.
        self.tables = {}
        for population, table in tables.items():
            table = table.dropna(subset=_XY)[[c for c in (*keys[-1:], "TRACK_ID", "FRAME", *_XY) if c in table.columns]]
            self.tables[population] = table.sort_values(["TRACK_ID", "FRAME"]) if "TRACK_ID" in table.columns else table
        fields = sorted({v for t in self.tables.values() for v in t[self.key].unique()}) if self.key else [None]

        controls = QHBoxLayout()
        self.position_cb = QComboBox()
        for field in fields:
            self.position_cb.addItem("all" if field is None else path_name(field), field)
        controls.addWidget(QLabel("position: "))
        controls.addWidget(self.position_cb, 30)
        self.slider = QLabeledSlider()
        controls.addWidget(QLabel("frame: "))
        controls.addWidget(self.slider, 60)
        self.trail_sb = QSpinBox()
        self.trail_sb.setRange(0, 1000)
        self.trail_sb.setSpecialValueText("no trail")
        self.trail_sb.setToolTip("Draw the path of each cell over this many frames before the current one.")
        controls.addWidget(QLabel("trail: "))
        controls.addWidget(self.trail_sb, 15)
        self.layout.addLayout(controls)

        self.scatters, self.trails = {}, {}
        from matplotlib.collections import LineCollection

        for k, population in enumerate(self.tables):
            color = _COLORS[k % len(_COLORS)]
            self.trails[population] = LineCollection([], colors=color, alpha=0.35, lw=1)
            self.ax.add_collection(self.trails[population])
            self.scatters[population] = self.ax.scatter([], [], s=28, color=color, alpha=0.6, lw=0,
                                                        label=population)
        self.ax.legend(loc="upper right", fontsize=8, markerscale=1.3)
        self.ax.set_aspect("equal")
        self.ax.invert_yaxis()
        self.ax.set(xlabel="x [px]", ylabel="y [px]")

        self.position_cb.currentIndexChanged.connect(self.set_position)
        self.slider.valueChanged.connect(self.draw_frame)
        self.trail_sb.valueChanged.connect(self.draw_frame)
        self.set_position()

    def set_position(self) -> None:
        field = self.position_cb.currentData()
        # The frames, tracks and positions of the field: a tick of the slider only reads them.
        self.current = {}
        for population, table in self.tables.items():
            mine = table if field is None else table[table[self.key] == field]
            tracks = mine["TRACK_ID"].to_numpy(float) if "TRACK_ID" in mine.columns else None
            self.current[population] = (mine["FRAME"].to_numpy(), tracks, mine[_XY].to_numpy(float))
        frames = np.concatenate([frames for frames, _, _ in self.current.values()])
        points = np.concatenate([xy for _, _, xy in self.current.values()])
        self.slider.blockSignals(True)
        self.slider.setRange(int(frames.min()), int(frames.max()))
        self.slider.blockSignals(False)
        if self.shape is not None:
            self.ax.set_xlim(0, self.shape[1])
            self.ax.set_ylim(self.shape[0], 0)
        elif len(points):
            self.ax.set_xlim(points[:, 0].min() - 10, points[:, 0].max() + 10)
            self.ax.set_ylim(points[:, 1].max() + 10, points[:, 1].min() - 10)
        self.draw_frame()

    def draw_frame(self) -> None:
        frame = self.slider.value()
        trail = self.trail_sb.value()
        for population, (frames, tracks, xy) in self.current.items():
            self.scatters[population].set_offsets(xy[frames == frame])
            paths = []
            if trail and tracks is not None:
                recent = (frames <= frame) & (frames >= frame - trail) & ~np.isnan(tracks)
                # The rows are sorted by track, then by frame.
                cuts = np.flatnonzero(np.diff(tracks[recent])) + 1
                paths = [path for path in np.split(xy[recent], cuts) if len(path) > 1]
            self.trails[population].set_segments(paths)
        self.canvas.draw_idle()


class ConfigSpatial(ResultWindows, SelectedTables, CelldetectiveWidget):
    """
    Relate the positions of two populations on the wells and positions
    selected in the control panel: are the moving cells (effectors, say)
    drawn to the reference cells (targets), or do they meet them by chance?
    """

    def __init__(self, parent_window: Optional[QMainWindow] = None) -> None:
        super().__init__()
        self.parent_window = parent_window
        self.control = parent_window.parent_window
        self.exp_dir = parent_window.exp_dir
        self.setWindowTitle("Spatial relations")
        self.setMinimumWidth(440)
        try:
            from celldetective.utils.experiment import get_image_shape

            self.shape = get_image_shape(self.exp_dir)
        except Exception:
            self.shape = None
        self.cols_per_pop = {}
        for population in self.control.populations:
            tables = self.tables_of(population)
            if tables:
                cols = list(extract_cols_from_table_list(tables))
                if all(c in cols for c in _XY + ["FRAME"]):
                    self.cols_per_pop[population] = (cols, tables[0])
        # The conditions of the wells ([Labels] of config.ini) that differ
        # between them, one column each in the loaded tables.
        try:
            from celldetective.utils.experiment import get_experiment_labels

            labels = get_experiment_labels(self.exp_dir)
        except Exception:
            labels = {}
        self.conditions = {key: key for _, key, _ in condition_covariates(labels).values()}
        self.conditions["well"] = "well_name"
        self.populate_widget()

    def populate_widget(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 30, 30, 30)
        populations = list(self.cols_per_pop)

        self.view_btn = QPushButton("view the positions")
        self.view_btn.setStyleSheet(self.button_style_sheet_2)
        self.view_btn.setToolTip("Every population on one plane, frame by frame, one color each.")
        self.view_btn.clicked.connect(self.view_positions)
        layout.addWidget(self.view_btn)

        layout.addWidget(QHSeperationLine())
        title = QLabel("Attraction or chance?")
        title.setStyleSheet(self.block_title)
        layout.addWidget(title, alignment=Qt.AlignCenter)

        self.reference_cb = QComboBox()
        self.reference_cb.addItems(populations)
        layout.addLayout(labeled_row("reference\npopulation: ", self.reference_cb,
                                     "The cells the others may be drawn to (targets, say)."))
        self.moving_cb = QComboBox()
        self.moving_cb.addItems(populations)
        if len(populations) > 1:
            self.moving_cb.setCurrentIndex(1)
        layout.addLayout(labeled_row("moving\npopulation: ", self.moving_cb,
                                     "The cells whose positions and motion are tested (effectors, say). Their\n"
                                     "tracks, shifted at random, give the cells blind to the reference ones."))

        self.contact_sb = QDoubleSpinBox()
        self.contact_sb.setRange(0.5, 10000)
        self.contact_sb.setDecimals(1)
        self.contact_sb.setValue(self.default_contact_distance())
        for cb in (self.reference_cb, self.moving_cb):
            cb.currentIndexChanged.connect(lambda: self.contact_sb.setValue(self.default_contact_distance()))
        layout.addLayout(labeled_row("contact\ndistance [px]: ", self.contact_sb,
                                     "Distance between centres below which two cells touch: the sum of their\n"
                                     "radii (estimated from their areas), or a little more. It must reach as far\n"
                                     "as the moving cells catch the reference ones: blind cells that grab what\n"
                                     "they graze would otherwise look attracted."))

        self.analyses = {}
        for name, tip in (
            ("arrivals", "Do free moving cells arrive in contact more often than blind ones?"),
            ("heading", "Do free moving cells head for the nearest reference cell, by distance?"),
            ("nearest distances", "The fraction of moving cells within each distance of the nearest\n"
                                  "reference cell. Cells on the reference cells count: retention raises it too."),
            ("pair correlation", "Pairs at each distance relative to blind cells, g(r): how far the moving\n"
                                 "cells gather around the reference cells. Cells in contact count too."),
            ("population distance", "The sliced Wasserstein distance between the two populations as wholes,\n"
                                    "frame by frame: a redistribution over the field rather than contacts."),
        ):
            check = QCheckBox(name)
            check.setToolTip(tip)
            check.setChecked(name in ("arrivals", "pair correlation"))
            layout.addWidget(check)
            self.analyses[name] = check

        self.split_cb = QComboBox()
        self.split_cb.addItems(["none", *self.conditions])
        layout.addLayout(labeled_row("separately\nper: ", self.split_cb,
                                     "Run each analysis once per value of a condition of the wells (config.ini),\n"
                                     "an antibody or a concentration, say, each against its own shifted tracks.\n"
                                     "The positions are the replicates: compare the conditions on the ratios\n"
                                     "of their positions (arrivals)."))

        self.max_distance_sb = QDoubleSpinBox()
        self.max_distance_sb.setRange(0, 100000)
        self.max_distance_sb.setSpecialValueText("auto")
        layout.addLayout(labeled_row("largest\ndistance [px]: ", self.max_distance_sb,
                                     "The farthest distance of the curves; auto: five contact distances."))
        self.windows_sb = QSpinBox()
        self.windows_sb.setRange(1, 1000)
        layout.addLayout(labeled_row("time windows: ", self.windows_sb,
                                     "Test each of this many windows of the movie on its own, for an attraction\n"
                                     "that builds up (a recruitment) or fades; 1 for the whole movie."))
        self.shifts_sb = QSpinBox()
        self.shifts_sb.setRange(9, 9999)
        self.shifts_sb.setValue(99)
        layout.addLayout(labeled_row("shifted copies: ", self.shifts_sb,
                                     "Copies of each position with its moving tracks shifted at random: the cells\n"
                                     "blind to the reference ones. More give finer p-values and bands, slower."))

        self.submit_btn = QPushButton("Submit")
        self.submit_btn.setStyleSheet(self.button_style_sheet)
        self.submit_btn.clicked.connect(self.run)
        layout.addWidget(self.submit_btn)

    def default_contact_distance(self) -> float:
        """The sum of the radii of the two populations, from their median areas."""
        radii = []
        for cb in (self.reference_cb, self.moving_cb):
            entry = self.cols_per_pop.get(cb.currentText())
            if entry is None or "area" not in entry[0]:
                return 20.0
            try:
                area = pd.read_csv(entry[1], usecols=["area"], nrows=2000)["area"].median()
                radii.append(np.sqrt(area / np.pi))
            except Exception:
                return 20.0
        return float(np.ceil(sum(radii)))

    def view_positions(self) -> None:
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            tables = {p: self.load(p) for p in self.cols_per_pop}
            tables = {p: t for p, t in tables.items() if t is not None}
            if not tables:
                generic_message("No table could be loaded for the selection.")
                return
            viewer = PositionViewer(tables, self.shape)
            viewer.show()
            center_window(viewer)
            self._keep(viewer)
        finally:
            QApplication.restoreOverrideCursor()

    def run(self) -> None:
        from celldetective import attraction

        reference, moving = self.reference_cb.currentText(), self.moving_cb.currentText()
        if reference == moving:
            generic_message("Choose two different populations.")
            return
        chosen = [name for name, check in self.analyses.items() if check.isChecked()]
        if not chosen:
            generic_message("Check at least one analysis.")
            return
        contact = self.contact_sb.value()
        max_distance = self.max_distance_sb.value() or 5 * contact
        time_bins = self.windows_sb.value() if self.windows_sb.value() > 1 else None
        shifts = self.shifts_sb.value()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            targets, effectors = self.load(reference), self.load(moving)
            if targets is None or effectors is None:
                raise ValueError("No table could be loaded for the selection.")
            common = dict(shape=self.shape, n_shifts=shifts, time_bins=time_bins)
            far = dict(max_distance=max_distance, **common)
            runs = {
                "arrivals": (attraction.arrival_test, (contact,), common, arrival_plot),
                "heading": (attraction.approach_bias, (contact,), far, approach_plot),
                "nearest distances": (attraction.nearest_target_distances, (), far, nearest_distance_plot),
                "pair correlation": (attraction.pair_correlation, (), far, pair_correlation_plot),
                "population distance": (attraction.population_distance, (), common, population_distance_plot),
            }
            split = self.split_cb.currentText()
            for name in chosen:
                test, args, options, plot = runs[name]
                title = f"{name.capitalize()}: {moving} to {reference}"
                if split == "none":
                    result = test(targets, effectors, *args, **options)
                else:
                    result = attraction.per_condition(test, targets, effectors, self.conditions[split], *args,
                                                      **options)
                    title += f", per {split}"
                self.show_table(result, title)
                self.show_figure(plot(result, condition_name=None if split == "none" else split), title)
        except Exception as e:
            logger.exception("Spatial analysis failed.")
            generic_message(f"The analysis failed: {e}")
        finally:
            QApplication.restoreOverrideCursor()
