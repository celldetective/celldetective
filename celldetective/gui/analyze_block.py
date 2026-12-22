from typing import Optional

from PyQt5.QtWidgets import (
    QFrame,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QSpacerItem,
    QSizePolicy, QMainWindow,
)
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QIcon
import os
from celldetective.gui.base.styles import Styles
from glob import glob

from celldetective.gui.base.components import generic_message
from celldetective.gui.base.utils import center_window


class AnalysisPanel(QFrame, Styles):
    def __init__(self, parent_window: QMainWindow, title: Optional[str] = None) -> None:
        """
        Initialize the AnalysisPanel.

        Parameters
        ----------
        parent_window : QMainWindow
            The parent window object.
        title : str, optional
            The title of the panel. Default is None.
        """

        super().__init__()
        self.parent_window = parent_window
        self.title = title
        if self.title is None:
            self.title = ""
        self.exp_channels = self.parent_window.exp_channels
        self.exp_dir = self.parent_window.exp_dir
        self.soft_path = self.parent_window.parent_window.soft_path
        self.pop_exists = False

        self.setFrameStyle(QFrame.StyledPanel | QFrame.Raised)
        self.grid = QVBoxLayout(self)
        self.grid.setSpacing(20)
        self.generate_header()

    def generate_header(self):
        """
        Read the mode and prepare a collapsable block to process a specific cell population.

        """

        panel_title = QLabel("Survival")
        panel_title.setStyleSheet(
            """
			font-weight: bold;
			padding: 0px;
			"""
        )

        self.grid.addWidget(panel_title, alignment=Qt.AlignCenter)

        self.survival_btn = QPushButton("plot survival")
        self.survival_btn.setIcon(
            QIcon(
                QIcon(
                    os.sep.join(
                        [self.soft_path, "celldetective", "icons", "survival2.png"]
                    )
                )
            )
        )
        self.survival_btn.setStyleSheet(self.button_style_sheet_2)
        self.survival_btn.setIconSize(QSize(35, 35))
        self.survival_btn.clicked.connect(self.configure_survival)
        self.grid.addWidget(self.survival_btn)

        self.hazard_btn = QPushButton("hazard model")
        self.hazard_btn.setIcon(
            QIcon(
                os.sep.join(
                    [self.soft_path, "celldetective", "icons", "hazard.png"]
                )
            )
        )
        self.hazard_btn.setToolTip(
            "Relate the hazard of an event of the cells, such as their death, to what\n"
            "may affect it frame by frame: their contacts, their measurements and the\n"
            "conditions of their wells, with a Cox model with time-varying covariates."
        )
        self.hazard_btn.setStyleSheet(self.button_style_sheet_2)
        self.hazard_btn.setIconSize(QSize(35, 35))
        self.hazard_btn.clicked.connect(self.configure_hazard)
        self.grid.addWidget(self.hazard_btn)

        spatial_lbl = QLabel("Positions")
        spatial_lbl.setStyleSheet(
            """
			font-weight: bold;
			padding: 0px;
			"""
        )
        self.grid.addWidget(spatial_lbl, alignment=Qt.AlignCenter)

        from fonticon_mdi6 import MDI6
        from superqt.fonticon import icon

        self.spatial_btn = QPushButton("spatial relations")
        self.spatial_btn.setIcon(icon(MDI6.scatter_plot_outline, color="black"))
        self.spatial_btn.setToolTip(
            "View the positions of every population frame by frame, and test whether\n"
            "the cells of one population are drawn to those of another or meet them\n"
            "by chance, against the same tracks shifted at random."
        )
        self.spatial_btn.setStyleSheet(self.button_style_sheet_2)
        self.spatial_btn.setIconSize(QSize(35, 35))
        self.spatial_btn.clicked.connect(self.configure_spatial)
        self.grid.addWidget(self.spatial_btn)

        signal_lbl = QLabel("Single-cell signals")
        signal_lbl.setStyleSheet(
            """
			font-weight: bold;
			padding: 0px;
			"""
        )

        self.grid.addWidget(signal_lbl, alignment=Qt.AlignCenter)

        self.plot_signal_btn = QPushButton("plot signals")
        self.plot_signal_btn.setIcon(
            QIcon(
                QIcon(
                    os.sep.join(
                        [self.soft_path, "celldetective", "icons", "signals_icon.png"]
                    )
                )
            )
        )
        self.plot_signal_btn.setStyleSheet(self.button_style_sheet_2)
        self.plot_signal_btn.setIconSize(QSize(35, 35))
        self.plot_signal_btn.clicked.connect(self.configure_plot_signals)
        self.grid.addWidget(self.plot_signal_btn)

        vertical_spacer = QSpacerItem(
            20, 40, QSizePolicy.Minimum, QSizePolicy.Expanding
        )
        self.grid.addItem(vertical_spacer)

    def check_for_tables(self):
        """
        Check for the existence of trajectory tables for the populations.
        """

        for population in self.parent_window.populations:
            tables = glob(
                self.exp_dir
                + os.sep.join(
                    ["W*", "*", "output", "tables", f"trajectories_{population}.csv"]
                )
            )
            if len(tables) > 0:
                self.pop_exists = True

    def configure_survival(self):
        """
        Open the survival analysis configuration window.
        """
        from celldetective.gui.survival_ui import ConfigSurvival

        self.check_for_tables()
        if self.pop_exists:
            self.config_survival = ConfigSurvival(self)
            self.config_survival.show()
            center_window(self.config_survival)
        else:
            generic_message("No population table could be found... Abort...")
            return None

    def configure_plot_signals(self):
        """
        Open the signal plotting configuration window.
        """
        from celldetective.gui.plot_signals_ui import ConfigSignalPlot

        self.check_for_tables()
        if self.pop_exists:
            self.config_signal_plot = ConfigSignalPlot(self)
            self.config_signal_plot.show()
            center_window(self.config_signal_plot)
        else:
            generic_message("No population table could be found... Abort...")
            return None

    def configure_hazard(self):
        """
        Open the hazard model configuration window.
        """
        from celldetective.gui.hazard_ui import ConfigHazard

        self.config_hazard = ConfigHazard(self)
        if not self.config_hazard.cols_per_pop:
            generic_message(
                "No population has an event time (t_* column): detect an event first."
            )
            return None
        self.config_hazard.show()
        center_window(self.config_hazard)

    def configure_spatial(self):
        """
        Open the window of the spatial relations between populations.
        """
        from celldetective.gui.spatial_ui import ConfigSpatial

        self.config_spatial = ConfigSpatial(self)
        if not self.config_spatial.cols_per_pop:
            generic_message("No population table has positions (POSITION_X, POSITION_Y, FRAME).")
            return None
        self.config_spatial.show()
        center_window(self.config_spatial)
