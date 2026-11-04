import json
import os
from glob import glob

import numpy as np
from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QDoubleValidator, QIntValidator
from PyQt5.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)
from fonticon_mdi6 import MDI6
from superqt.fonticon import icon

from celldetective import get_software_location
from celldetective.gui.base.control_panel_block import ControlPanelBlock
from celldetective.gui.base.styles import Styles
from celldetective.gui.base.help_panel import HelpButton, open_help, open_help_menu
from celldetective.gui.gui_utils import generic_message
from celldetective.preprocessing import (
    CORRECTED_PREFIX,
    already_corrected_movies,
    first_step_outputs,
)
from celldetective.gui.layouts import (
    BackgroundFitCorrectionLayout,
    BackgroundModelFreeCorrectionLayout,
    ChannelOffsetOptionsLayout,
    ProtocolDesignerLayout,
    RegistrationOptionsLayout,
)
from celldetective.utils.experiment import extract_experiment_channels
from celldetective import get_logger

logger = get_logger(__name__)

# Window title of each correction type launched from the protocol list.
CORRECTION_TITLES = {
    "model-free": "Model-Free Background Correction",
    "fit": "Fit Background Correction",
    "offset": "Offset Correction",
    "registration": "Stack Registration",
}


class PreprocessingPanel(ControlPanelBlock, Styles):

    def __init__(self, parent_window: QMainWindow) -> None:
        """
        Initialize the PreprocessingPanel.

        Parameters
        ----------
        parent_window : QMainWindow
            The parent window.
        """

        super().__init__("PREPROCESSING", parent_window)
        self.exp_channels = self.parent_window.exp_channels
        self.exp_dir = self.parent_window.exp_dir
        self.wells = np.array(self.parent_window.wells, dtype=str)
        exp_config = self.exp_dir + "config.ini"
        self.channel_names, self.channels = extract_experiment_channels(self.exp_dir)
        self.channel_names = np.array(self.channel_names)
        self.background_correction = []
        self.onlyFloat = QDoubleValidator()
        self.onlyInt = QIntValidator()

        self.generate_header()

    def generate_header(self):
        """
        Prepare the collapsable block holding the preprocessing options.
        """

        self.populate_contents()
        self.set_content(self.ContentsFrame)

    def populate_contents(self):
        """
        Populate the content area with preprocessing options.
        """

        self.ContentsFrame = QFrame()
        self.grid_contents = QGridLayout(self.ContentsFrame)

        self.model_free_correction_layout = BackgroundModelFreeCorrectionLayout(self)
        self.fit_correction_layout = BackgroundFitCorrectionLayout(self)

        self.protocol_layout = ProtocolDesignerLayout(
            parent_window=self,
            tab_layouts=[self.fit_correction_layout, self.model_free_correction_layout],
            tab_names=["Fit", "Model-free"],
            title="BACKGROUND CORRECTION",
            list_title="Corrections to apply:",
        )

        self.help_background_btn = HelpButton("Help me correct the background")
        self.help_background_btn.clicked.connect(self.help_background)

        self.protocol_layout.title_layout.addWidget(
            self.help_background_btn, 5, alignment=Qt.AlignRight
        )

        self.channel_offset_correction_layout = QVBoxLayout()

        self.channel_shift_lbl = QLabel("CHANNEL OFFSET CORRECTION")
        self.channel_shift_lbl.setStyleSheet(
            """
			font-weight: bold;
			padding: 0px;
			"""
        )
        self.channel_offset_correction_layout.addWidget(
            self.channel_shift_lbl, alignment=Qt.AlignCenter
        )

        self.channel_offset_options_layout = ChannelOffsetOptionsLayout(self)
        self.channel_offset_correction_layout.addLayout(
            self.channel_offset_options_layout
        )

        self.protocol_layout.correction_layout.addWidget(QLabel(""))
        self.protocol_layout.correction_layout.addLayout(
            self.channel_offset_correction_layout
        )

        self.registration_layout = QVBoxLayout()
        self.registration_lbl = QLabel("STACK REGISTRATION")
        self.registration_lbl.setStyleSheet(
            """
			font-weight: bold;
			padding: 0px;
			"""
        )
        self.registration_layout.addWidget(
            self.registration_lbl, alignment=Qt.AlignCenter
        )
        self.registration_options_layout = RegistrationOptionsLayout(self)
        self.registration_layout.addLayout(self.registration_options_layout)

        self.protocol_layout.correction_layout.addWidget(QLabel(""))
        self.protocol_layout.correction_layout.addLayout(self.registration_layout)

        self.grid_contents.addLayout(self.protocol_layout, 0, 0, 1, 4)

        self.submit_preprocessing_btn = QPushButton("Submit")
        self.submit_preprocessing_btn.setStyleSheet(self.button_style_sheet)
        self.submit_preprocessing_btn.clicked.connect(self.launch_preprocessing)

        self.grid_contents.addWidget(self.submit_preprocessing_btn, 1, 0, 1, 4)

    def add_offset_instructions_to_parent_list(self):
        """
        Add offset instructions to the parent list.
        """
        logger.info("adding instructions")

    def launch_preprocessing(self):
        """
        Launch the preprocessing task based on selected options.
        """

        msgBox1 = QMessageBox()
        msgBox1.setIcon(QMessageBox.Question)
        msgBox1.setText(
            "Do you want to apply the preprocessing\nto all wells and positions?"
        )
        msgBox1.setWindowTitle("Selection")
        msgBox1.setStandardButtons(
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel
        )
        returnValue = msgBox1.exec()
        if returnValue == QMessageBox.Cancel:
            return None
        elif returnValue == QMessageBox.Yes:
            self.parent_window.well_list.selectAll()
            self.parent_window.position_list.selectAll()
            # With several wells, the position list is the one of the first well: "all" must
            # not be sent as its indices, since wells can hold different numbers of positions.
            well_option = "*"
            position_option = "*"
        elif returnValue == QMessageBox.No:
            msgBox2 = QMessageBox()
            msgBox2.setIcon(QMessageBox.Question)
            msgBox2.setText(
                "Do you want to apply the preprocessing\nto the positions selected at the top only?"
            )
            msgBox2.setWindowTitle("Selection")
            msgBox2.setStandardButtons(
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel
            )
            returnValue = msgBox2.exec()
            if returnValue == QMessageBox.Cancel:
                return None
            if returnValue == QMessageBox.No:
                return None
            well_option = self.parent_window.well_list.getSelectedIndices()
            position_option = self.parent_window.position_list.getSelectedIndices()
            if not well_option or not position_option:
                generic_message("Please select at least one well and one position.", "warning")
                return None

        logger.info("Proceed with correction...")

        corrections = [
            protocol
            for protocol in self.protocol_layout.protocols
            if protocol["correction_type"] in CORRECTION_TITLES
        ]
        if not corrections:
            return None

        if not self.confirm_correcting_corrected_movies(well_option, position_option):
            logger.info("Preprocessing cancelled: the movies are already corrected.")
            return None

        # The steps after the first read, position by position, what the first one writes. Known
        # from now only: once written, those stacks can themselves match the movie prefix.
        source_stacks = None
        if len(corrections) > 1:
            source_stacks = first_step_outputs(self.exp_dir, well_option, position_option)

        steps = []
        for k, correction_protocol in enumerate(corrections):
            correction_type = correction_protocol["correction_type"]
            title = CORRECTION_TITLES[correction_type]
            logger.info(f"Step {k + 1}: {title}; {correction_protocol=}")
            step = {
                "exp_dir": self.exp_dir,
                "well_option": well_option,
                "position_option": position_option,
                "movie_prefix": None,
                "export_prefix": CORRECTED_PREFIX,
                "export": True,
                "return_stacks": False,
                "source_stacks": None,
                "step_title": title,
            }
            if k > 0:
                # Read and overwrite the output of the first step. The movie prefix is only for
                # the log: source_stacks selects what the step reads.
                step.update(
                    movie_prefix=CORRECTED_PREFIX,
                    export_prefix=None,
                    source_stacks=source_stacks,
                )
            if correction_type in ("model-free", "fit"):
                step["activation_protocol"] = [["gauss", 2], ["std", 4]]
            step.update(correction_protocol)
            steps.append(step)

        from celldetective.gui.workers import ProgressWindow
        from celldetective.processes.background_correction import (
            BackgroundCorrectionProcess,
        )

        self.job = ProgressWindow(
            BackgroundCorrectionProcess,
            parent_window=None,
            title=steps[0]["step_title"] if len(steps) == 1 else "Preprocessing",
            position_info=False,
            process_args={"steps": steps},
        )
        if self.job.exec_() == QDialog.Rejected:
            logger.info("Preprocessing cancelled.")
            return None
        logger.info("Done.")

    def confirm_correcting_corrected_movies(self, well_option, position_option) -> bool:
        """
        Warn if the movie prefix selects stacks that a previous correction wrote.

        Parameters
        ----------
        well_option, position_option : str or list of int
            Selection of wells and positions.

        Returns
        -------
        bool
            True if there is nothing to warn about or the user accepts correcting them again.
        """

        movies = already_corrected_movies(self.exp_dir, well_option, position_option)
        if not movies:
            return True

        names = sorted({(os.path.basename(path), output) for path, output in movies})
        examples = "\n\n".join(
            f"Reads: {name}\nWrites: {output}" for name, output in names[:3]
        )
        if len(names) > 3:
            examples += f"\n\n... and {len(names) - 3} more."

        msgBox = QMessageBox()
        msgBox.setIcon(QMessageBox.Warning)
        msgBox.setWindowTitle("Already corrected")
        msgBox.setText(
            f"{len(movies)} selected position(s) would read a stack that a previous "
            "correction wrote, and correct it a second time."
        )
        msgBox.setInformativeText(
            f"{examples}\n\nTo correct the raw movies instead, cancel and "
            "change the movie prefix of the experiment."
        )
        msgBox.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
        msgBox.button(QMessageBox.Yes).setText("Correct again")
        msgBox.setDefaultButton(QMessageBox.Cancel)
        return msgBox.exec() == QMessageBox.Yes

    def locate_image(self):
        """
        Load the first frame of the first movie found in the experiment folder as a sample.
        """

        logger.info(f"{self.parent_window.pos}")
        movies = glob(
            self.parent_window.pos
            + os.sep.join(["movie", f"{self.parent_window.movie_prefix}*.tif"])
        )

        if len(movies) == 0:
            msgBox = QMessageBox()
            msgBox.setIcon(QMessageBox.Warning)
            msgBox.setText("Please select a position containing a movie...")
            msgBox.setWindowTitle("Warning")
            msgBox.setStandardButtons(QMessageBox.Ok)
            returnValue = msgBox.exec()
            if returnValue == QMessageBox.Ok:
                self.current_stack = None
                return None
        else:
            self.current_stack = movies[0]

    def help_background(self):
        """
        Helper to choose a background correction.
        """

        open_help(
            "preprocessing.json",
            "Correcting the background",
            docs_url="https://celldetective.readthedocs.io/en/latest/preprocessing.html",
            parent=self,
        )

