from typing import Optional

from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QSpinBox,
    QWidget,
    QLineEdit,
    QVBoxLayout,
    QLabel,
    QHBoxLayout,
    QPushButton,
    QMainWindow,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QDoubleValidator
from celldetective.gui.base.components import generic_message
from superqt import QColormapComboBox
from celldetective.gui.generic_signal_plot import SurvivalPlotWidget
from celldetective import (
    get_software_location,
)
from celldetective.utils.data_cleaning import extract_cols_from_table_list
from celldetective.utils.parsing import (
    _extract_labels_from_config,
    extract_cols_from_query,
)
from celldetective.utils.data_loaders import load_experiment_tables
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

plt.rcParams["svg.fonttype"] = "none"
from glob import glob
from celldetective import get_logger
from celldetective.gui.base.components import CelldetectiveWidget
from celldetective.gui.gui_utils import ResultWindows, labeled_row, path_name, style_axes
from matplotlib import colormaps
from celldetective.events import OTHERS_SHARE, compute_survival
from celldetective.gui.base.styles import CELLDETECTIVE_BLUE, DANGER_COLOR, MUTED_INK
from celldetective.hazard import neighborhood_name, neighborhoods_of
from celldetective.relative_measurements import expand_pair_table
import matplotlib.cm
from celldetective.neighborhood import extract_neighborhood_in_pair_table

logger = get_logger(__name__)

# The clocks a survival can be measured against besides time, for each
# neighborhood: what each frame adds to the clock (see contact_exposure).
_CONTACT_CLOCKS = {
    "time in contact": "in_contact",
    "neighbors x time": "n_neighbors",
}
# The pair populations split by encounter, one unit per contact episode.
_ENCOUNTERS = "encounters"


def _short_neighborhood(neighborhood: str) -> str:
    """``contact_3_px`` from ``neighborhood_(targets-effectors)_contact_3_px``."""
    name = neighborhood[len("neighborhood_"):] if neighborhood.startswith("neighborhood_") else neighborhood
    if name.startswith("(") and ")_" in name:
        return name.split(")_", 1)[1]
    return name[len("self_"):] if name.startswith("self_") else name


def _cause_color(cause: str) -> str:
    if cause.startswith("reference"):
        return DANGER_COLOR
    if cause.startswith("neighbor"):
        return CELLDETECTIVE_BLUE
    return MUTED_INK


def contact_ending_plot(endings: pd.DataFrame, FrameToMin: float, split_shared: bool = False):
    """How the encounters end (see `celldetective.events.encounter_endings`):
    for each well, the fraction of contacts still going on against their
    duration, and the cumulative incidence of each cause of their end (the
    fraction of contacts it has ended by then, the other causes competing),
    with its 95% band. At each duration the curves sum to 1. With
    ``split_shared``, an event shared between encounters is credited to each
    by its share (see `celldetective.events.split_shared_events`)."""
    from celldetective.events import fit_contact_survival, split_shared_events

    wells = list(dict.fromkeys(endings["well"])) if "well" in endings.columns else [None]
    fig, axes = plt.subplots(1, len(wells), figsize=(4.6 * len(wells) + 1.6, 3.4), layout="constrained",
                             sharey=True, squeeze=False)
    for ax, well in zip(axes[0], wells):
        group = endings if well is None else endings[endings["well"] == well]
        km, incidences = fit_contact_survival(group, FrameToMin, split_shared=split_shared)
        # A share of an event counts as such.
        credited = split_shared_events(group, split_shared).groupby("cause")["weight"].sum()
        survival = km.survival_function_.iloc[:, 0]
        ax.step(survival.index, survival.to_numpy(), where="post", color="black", lw=1.5,
                label="still in contact")
        for cause, incidence in incidences.items():
            color = _cause_color(cause)
            n = credited[cause]
            ax.step(incidence.index, incidence["incidence"], where="post", color=color, lw=2,
                    ls=":" if cause.endswith(OTHERS_SHARE) else "-", label=f"{cause} (n={n:.3g})")
            ax.fill_between(incidence.index, incidence["ci_lower"], incidence["ci_upper"], step="post",
                            color=color, alpha=0.12, lw=0)
        censored = int((group["ended"] == 0).sum())
        title = "all wells" if well is None else path_name(well)
        ax.set_title(f"{title}: {len(group)} contacts, {censored} censored", fontsize=9, loc="left")
        ax.set(xlabel="contact duration [min]", ylim=(0, 1.02))
        style_axes(ax)
    axes[0, 0].set_ylabel("fraction of contacts")
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8)
    return fig


class ConfigSurvival(ResultWindows, CelldetectiveWidget):
    """
    UI to set survival instructions.

    """

    def __init__(self, parent_window: Optional[QMainWindow] = None) -> None:
        """
        Initialize the ConfigSurvival widget.

        Parameters
        ----------
        parent_window : QMainWindow, optional
            The parent window.
        """

        super().__init__()
        self.parent_window = parent_window
        self.setWindowTitle("Configure survival")

        self.exp_dir = self.parent_window.exp_dir
        self.soft_path = get_software_location()
        self.exp_config = self.exp_dir + "config.ini"
        self.wells = np.array(self.parent_window.parent_window.wells, dtype=str)
        self.well_labels = _extract_labels_from_config(self.exp_config, len(self.wells))
        self.FrameToMin = self.parent_window.parent_window.FrameToMin
        self.float_validator = QDoubleValidator()
        self.auto_close = False

        self.well_option = (
            self.parent_window.parent_window.well_list.getSelectedIndices()
        )
        self.position_option = (
            self.parent_window.parent_window.position_list.getSelectedIndices()
        )
        self.interpret_pos_location()
        # self.config_path = self.exp_dir + self.config_name

        self.screen_height = (
            self.parent_window.parent_window.parent_window.screen_height
        )

        self.setMinimumWidth(350)
        self.populate_widget()
        if self.auto_close:
            self.close()

    def interpret_pos_location(self):
        """
        Read the well/position selection from the control panel to decide which data to load
        Set position_indices to None if all positions must be taken

        """

        self.well_indices = (
            self.parent_window.parent_window.well_list.getSelectedIndices()
        )
        self.position_indices = (
            self.parent_window.parent_window.position_list.getSelectedIndices()
        )
        if not self.position_indices:
            self.position_indices = None

    def populate_widget(self):
        """
        Create the multibox design.

        """

        # Create button widget and layout
        main_layout = QVBoxLayout()
        self.setLayout(main_layout)
        main_layout.setContentsMargins(30, 30, 30, 30)

        panel_title = QLabel("Options")
        panel_title.setStyleSheet(
            """
			font-weight: bold;
			padding: 0px;
			"""
        )
        main_layout.addWidget(panel_title, alignment=Qt.AlignCenter)

        # Filled by the choice of the population, made below.
        self.clock_cb = QComboBox()
        self.window_sb = QSpinBox()
        self.window_sb.setRange(0, 1000)
        self.window_sb.setValue(3)
        self.encounter_options = QWidget()
        self.split_shared_check = QCheckBox("split shared events")

        pops = []
        self.cols_per_pop = {}
        # The pair populations split by encounter: their pair and neighborhood.
        self.encounter_populations = {}
        for population in self.parent_window.parent_window.populations:
            tables = glob(
                self.exp_dir
                + os.sep.join(
                    ["W*", "*", "output", "tables", f"trajectories_{population}.csv"]
                )
            )
            if len(tables) > 0:
                pops.append(population)
                cols = extract_cols_from_table_list(tables)

                # check for neighbor pairs
                neigh_cols = [
                    c for c in cols if c.startswith("inclusive_count_neighborhood")
                ]
                neigh_pairs = [
                    c.split("_(")[-1].split(")_")[0].split("-") for c in neigh_cols
                ]
                neigh_pairs = ["-".join(c) for c in neigh_pairs]
                for k in range(len(neigh_pairs)):
                    if "_self_" in neigh_pairs[k]:
                        neigh_pairs[k] = "-".join([population, population])
                pops.extend(neigh_pairs)
                for pair, column in zip(neigh_pairs, neigh_cols):
                    neighborhood = neighborhood_name(column)
                    label = f"{pair} {_ENCOUNTERS} ({_short_neighborhood(neighborhood)})"
                    self.encounter_populations[label] = (pair, neighborhood)

                self.cols_per_pop.update({population: cols})
        pops.extend(self.encounter_populations)

        labels = [
            QLabel("population: "),
            QLabel("time of\nreference: "),
            QLabel("time of\ninterest: "),
            QLabel("cmap: "),
        ]  # QLabel('class: '),
        self.cb_options = [pops, ["0"], [], []]  # ['class'],
        self.cbs = [QComboBox() for _ in range(len(labels))]

        self.cbs[-1] = QColormapComboBox()
        self.cbs[0].currentIndexChanged.connect(self.set_classes_and_times)

        choice_layout = QVBoxLayout()
        choice_layout.setContentsMargins(20, 20, 20, 20)
        for i in range(len(labels)):
            hbox = QHBoxLayout()
            hbox.addWidget(labels[i], 33)
            hbox.addWidget(self.cbs[i], 66)
            if i < len(labels) - 1:
                self.cbs[i].addItems(self.cb_options[i])
            choice_layout.addLayout(hbox)

        all_cms = list(colormaps)
        for cm in all_cms:
            if hasattr(matplotlib.cm, str(cm).lower()):
                try:
                    self.cbs[-1].addColormap(cm.lower())
                except Exception as e:
                    logger.debug(f"Could not add colormap '{cm}' to selector: {e}")

        main_layout.addLayout(choice_layout)

        select_layout = QHBoxLayout()
        select_layout.addWidget(QLabel("select cells\nwith query: "), 33)
        self.query_le = QLineEdit()
        select_layout.addWidget(self.query_le, 66)
        main_layout.addLayout(select_layout)

        time_cut_layout = QHBoxLayout()
        cut_time_lbl = QLabel("cut obs.\ntime [min]: ")
        cut_time_lbl.setToolTip(
            "Filter out later events from\nthe analysis (in absolute time)."
        )
        time_cut_layout.addWidget(cut_time_lbl, 33)
        self.query_time_cut = QLineEdit()
        self.query_time_cut.setValidator(self.float_validator)
        time_cut_layout.addWidget(self.query_time_cut, 66)
        main_layout.addLayout(time_cut_layout)

        clock_tip = (
            "The clock of the survival. time: the time since the reference.\n"
            "time in contact: only the time the cell spends with at least one neighbor of\n"
            "the neighborhood counts, so that a cell seldom touched is not mistaken for a\n"
            "resistant one; a plateau then means cells that resist the contacts.\n"
            "neighbors x time: each neighbor counts, two at once count double.\n"
            "Offered for the neighborhoods computed for a single population."
        )
        main_layout.addLayout(labeled_row("survival\nagainst: ", self.clock_cb, clock_tip))

        encounter_layout = QVBoxLayout(self.encounter_options)
        encounter_layout.setContentsMargins(0, 0, 0, 0)
        window_tip = (
            "An event of a cell (its death, say) belongs to an encounter when it happens\n"
            "during the contact or within this many frames after it: a death can be seen\n"
            "some frames after the lethal hit, once the cells have parted."
        )
        encounter_layout.addLayout(labeled_row("event window\n[frames]: ", self.window_sb, window_tip))
        self.split_shared_check.setToolTip(
            "When an event of a cell belongs to several encounters (a target dying in\n"
            "contact with two effectors, an effector dying or dividing while touching two\n"
            "targets...), credit each with its share of it, 1 / their number, the rest\n"
            "counting as censored: each event then counts once in all. It applies to any\n"
            "event of the reference or neighbor cells, as the time of interest and as a\n"
            "cause of the end of the contacts. Unchecked, each encounter is credited with\n"
            "the whole event."
        )
        encounter_layout.addWidget(self.split_shared_check)
        main_layout.addWidget(self.encounter_options)

        self.set_classes_and_times()
        self.cbs[1].setCurrentText("t_firstdetection")

        time_calib_layout = QHBoxLayout()
        time_calib_layout.setContentsMargins(20, 20, 20, 20)
        time_calib_layout.addWidget(QLabel("time calibration\n(frame to min)"), 33)
        self.time_calibration_le = QLineEdit(str(self.FrameToMin).replace(".", ","))
        self.time_calibration_le.setValidator(self.float_validator)
        time_calib_layout.addWidget(self.time_calibration_le, 66)
        # time_calib_layout.addWidget(QLabel(' min'))
        main_layout.addLayout(time_calib_layout)

        self.submit_btn = QPushButton("Submit")
        self.submit_btn.setStyleSheet(self.button_style_sheet)
        self.submit_btn.clicked.connect(self.process_survival)
        main_layout.addWidget(self.submit_btn)

        # self.populate_left_panel()
        # grid.addLayout(self.left_side, 0, 0, 1, 1)

        # self.setCentralWidget(self.scroll_area)
        # self.show()

    def set_classes_and_times(self):
        """
        Update available classes and time points based on the selected population.
        """

        # Look for all classes and times
        self.neighborhood_keys = None
        self.population = self.cbs[0].currentText()
        # A pair population split by encounter: the pairs of its neighborhood.
        self.encounter_neighborhood = None
        if self.population in self.encounter_populations:
            self.population, self.encounter_neighborhood = self.encounter_populations[self.population]
        pop_split = self.population.split("-")

        if len(pop_split) == 2:

            self.population = "pairs"
            tables_pairs = glob(
                self.exp_dir
                + os.sep.join(
                    ["W*", "*", "output", "tables", f"trajectories_pairs.csv"]
                )
            )
            if not tables_pairs:
                logger.warning(
                    "No pair table found. Please compute the pair measurements."
                )
                return None
            self.cols_pairs = extract_cols_from_table_list(tables_pairs)

            self.population_reference = pop_split[0]
            self.population_neigh = pop_split[1]

            cols_ref = self.cols_per_pop[self.population_reference]
            cols_neigh = self.cols_per_pop[self.population_neigh]

            time_cols_ref = np.array(
                [s.startswith("t_") or s == "t0" for s in cols_ref]
            )
            if len(time_cols_ref) > 0:
                time_cols_ref = list(cols_ref[time_cols_ref])
                time_cols_ref = ["reference_" + t for t in time_cols_ref]

            time_cols_neigh = np.array(
                [s.startswith("t_") or s == "t0" for s in cols_neigh]
            )
            if len(time_cols_neigh) > 0:
                time_cols_neigh = list(cols_neigh[time_cols_neigh])
                time_cols_neigh = ["neighbor_" + t for t in time_cols_neigh]

            if self.population_reference != self.population_neigh:
                self.neighborhood_keys = [
                    c[16:]
                    for c in cols_ref
                    if c.startswith("inclusive_count_neighborhood")
                    and str(self.population_neigh) in c
                ]
            else:
                self.neighborhood_keys = [
                    c[16:]
                    for c in cols_ref
                    if c.startswith("inclusive_count_neighborhood")
                    and str(self.population_neigh) not in c
                ]

            logger.debug(f"Neighborhood keys: {self.neighborhood_keys}")

            time_idx = np.array(
                [s.startswith("t_") or s.startswith("t0") for s in self.cols_pairs]
            )
            time_cols_pairs = list(self.cols_pairs[time_idx])

            time_columns = time_cols_ref + time_cols_neigh + time_cols_pairs
            if self.encounter_neighborhood is not None:
                time_columns += ["t_encounter", "t_separation"]

        else:
            self.all_columns = self.cols_per_pop[self.population]
            time_idx = np.array(
                [s.startswith("t_") or s == "t0" for s in self.all_columns]
            )

            try:
                time_columns = list(self.all_columns[time_idx])
            except (IndexError, KeyError):
                logger.warning("No column starts with 't_' for time reference.")
                self.auto_close = True
                return None

        self.cbs[1].clear()
        self.cbs[1].addItems(np.unique(self.cb_options[1] + time_columns))
        self.cbs[1].setCurrentText("t_firstdetection")

        self.cbs[2].clear()
        self.cbs[2].addItems(np.unique(self.cb_options[2] + time_columns))
        if self.encounter_neighborhood is not None:
            # By default, how long the contacts last.
            self.cbs[1].setCurrentText("t_encounter")
            self.cbs[2].setCurrentText("t_separation")

        # A contact exposure is a clock of single cells with a neighborhood.
        self.clock_cb.clear()
        self.clock_cb.addItem("time")
        if self.neighborhood_keys is None:
            self.clock_cb.addItems(
                [f"{clock}: {n}" for n in neighborhoods_of(self.all_columns) for clock in _CONTACT_CLOCKS]
            )
        self.clock_cb.setEnabled(self.clock_cb.count() > 1)
        self.encounter_options.setVisible(self.encounter_neighborhood is not None)
        self.adjustSize()

    def process_survival(self):
        """
        Process the survival analysis based on the selected parameters.
        """

        # Validate that reference time and time of interest are different
        time_of_reference = self.cbs[1].currentText()
        time_of_interest = self.cbs[2].currentText()
        if time_of_reference == time_of_interest:
            generic_message("Reference time and time of interest must be different.")
            return None

        self.FrameToMin = float(self.time_calibration_le.text().replace(",", "."))
        self.time_of_interest = time_of_interest
        if self.time_of_interest == "t0":
            self.class_of_interest = "class"
        elif self.time_of_interest.startswith("t0"):
            self.class_of_interest = self.time_of_interest.replace("t0_", "class_")
        else:
            self.class_of_interest = self.time_of_interest.replace("t_", "class_")

        # read instructions from combobox options
        self.load_available_tables_local()
        if self.df is not None:
            self.set_clock()

            try:
                query_text = self.query_le.text()
                if query_text != "":
                    cols = extract_cols_from_query(query_text)
                    missing_cols = [c for c in cols if c not in self.df.columns]
                    if missing_cols:
                        generic_message(
                            f"Query error: the following columns were not found in the table:\n{missing_cols}\n\nPlease check your column names."
                        )
                        return None

                    self.df = self.df.query(query_text)
            except pd.errors.UndefinedVariableError as e:
                logger.warning(f"Query failed - undefined variable: {e}")
                generic_message(
                    f"Query error: column not found.\n{e}\n\nPlease check your column names."
                )
                return None
            except SyntaxError as e:
                logger.warning(f"Query failed - syntax error: {e}")
                generic_message(
                    f"Query syntax error: {e}\n\nCheck your query format (e.g., 'column > 100')."
                )
                return None
            except Exception as e:
                logger.warning(f"Query not applied: {e}")
                generic_message(f"Query could not be applied: {e}")
                return None

            self.interpret_pos_location()

            if self.class_of_interest in list(self.df.columns) and self.cbs[
                2
            ].currentText() in list(self.df.columns):
                self.compute_survival_functions()
                if self.encounter_neighborhood is not None and self.time_of_interest == "t_separation":
                    self.show_encounter_endings()
            else:
                generic_message(
                    "The class and/or event time of interest is not found in the dataframe..."
                )
                return None

            if "survival_fit" in list(self.df_pos_info.columns):
                self.plot_window = SurvivalPlotWidget(
                    parent_window=self,
                    df=self.df,
                    df_pos_info=self.df_pos_info,
                    df_well_info=self.df_well_info,
                    title="plot survivals",
                    clock_label=self.clock_label,
                    clock_max=self.clock_max,
                )
                self.plot_window.show()
            else:
                generic_message(
                    "No survival function was successfully computed...\nCheck your parameter choice."
                )
                return None

    def set_clock(self):
        """
        Write the exposure column of the chosen clock in the table, with the
        label and the end of the axis of the survival plot.
        """
        self.exposure = None
        self.clock_label = "time [min]"
        self.clock_max = (self.df["FRAME"].max() + 2) * self.FrameToMin
        choice = self.clock_cb.currentText()
        if self.encounter_neighborhood is not None:
            self.clock_label = "time since the encounter [min]"
            return
        if ": " not in choice:
            return
        from celldetective.hazard import contact_exposure

        clock, neighborhood = choice.split(": ", 1)
        self.exposure = "_survival_exposure"
        self.df[self.exposure] = contact_exposure(self.df, neighborhood, _CONTACT_CLOCKS[clock])
        self.clock_label = f"{clock} [min]"
        # Neighbors x time can outgrow time.
        peak = self.df.groupby(["position", "TRACK_ID"])[self.exposure].sum().max()
        self.clock_max = max(self.clock_max, (peak + 2) * self.FrameToMin)

    def show_encounter_endings(self):
        """
        How the encounters end, from their start: a table of the encounters
        with their duration and cause, and the cumulative incidence of each
        cause (a cell's event, or the cells parting).
        """
        from celldetective.events import encounter_endings

        endings = encounter_endings(self.df)
        if endings.empty:
            return
        self.show_table(endings, f"Encounters: {self.encounter_neighborhood}")
        figure = contact_ending_plot(endings, self.FrameToMin, split_shared=self.split_shared_check.isChecked())
        self.show_figure(figure, "How the encounters end")

    def load_available_tables_local(self):
        """
        Load the tables of the selected wells/positions from the control Panel for the population of interest

        """

        self.well_option = (
            self.parent_window.parent_window.well_list.getSelectedIndices()
        )
        self.position_option = (
            self.parent_window.parent_window.position_list.getSelectedIndices()
        )

        self.df, self.df_pos_info = load_experiment_tables(
            self.exp_dir,
            well_option=self.well_option,
            position_option=self.position_option,
            population=self.population,
            return_pos_info=True,
        )

        if self.df is None:
            generic_message("No table could be found.. Abort.")
            return None
        else:
            self.df_well_info = self.df_pos_info.loc[
                :, ["well_path", "well_index", "well_name", "well_number", "well_alias"]
            ].drop_duplicates()

        if self.population == "pairs":
            self.df = expand_pair_table(self.df)
            if not self.neighborhood_keys:
                logger.warning("No neighborhood key found for this pair population; skipping neighborhood extraction.")
            else:
                # The encounters need the frames out of contact too, to see
                # when a contact ends.
                encounters = self.encounter_neighborhood
                if encounters is not None and f"status_{encounters}" not in self.df.columns:
                    generic_message(f"The pairs of {encounters} were not measured.")
                    self.df = None
                    return None
                self.df = extract_neighborhood_in_pair_table(
                    self.df,
                    reference_population=self.population_reference,
                    neighbor_population=self.population_neigh,
                    neighborhood_key=encounters or self.neighborhood_keys[0],
                    contact_only=encounters is None,
                )
                if encounters is not None:
                    from celldetective.events import split_pairs_by_encounter

                    self.df = split_pairs_by_encounter(self.df, encounters, window=self.window_sb.value())

    def compute_survival_functions(self):
        """
        Compute survival functions for the selected data and update the display.
        """

        cut_observation_time = None
        try:
            if self.query_time_cut.text() != "":
                cut_observation_time = (
                    float(self.query_time_cut.text().replace(",", "."))
                    / self.FrameToMin
                )
                if not 0 < cut_observation_time <= (self.df["FRAME"].max()):
                    logger.warning(
                        "Invalid cut time (larger than movie length). Not applied."
                    )
                    cut_observation_time = None
        except Exception as e:
            logger.debug(f"Cut time parsing error: {e}")

        from celldetective.events import share_column

        # The share of the event each encounter is credited with, when split.
        share = None
        if self.encounter_neighborhood is not None and self.split_shared_check.isChecked():
            share = share_column(self.cbs[2].currentText())
            if share not in self.df.columns:
                share = None
        options = dict(
            t_reference=self.cbs[1].currentText(),
            FrameToMin=self.FrameToMin,
            cut_observation_time=cut_observation_time,
            pairs=self.neighborhood_keys is not None,
            exposure=self.exposure,
            share=share,
        )

        # Per position, then per well survival
        for info, column, key in (
            (self.df_pos_info, "pos_path", "position"),
            (self.df_well_info, "well_path", "well"),
        ):
            for block, group in self.df.groupby(key):
                ks = compute_survival(group, self.class_of_interest, self.cbs[2].currentText(), **options)
                logger.debug(f"Survival fit of {block}: {ks}")
                if ks is not None:
                    info.loc[info[column] == block, "survival_fit"] = ks

        self.df_pos_info.loc[:, "select"] = True
        self.df_well_info.loc[:, "select"] = True
