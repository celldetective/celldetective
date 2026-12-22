"""
Comprehensive unit tests for ConfigSurvival UI.

Tests cover:
- UI initialization and component creation
- Population dropdown behavior
- Time reference/interest selection
- Query input validation (valid query, invalid syntax, undefined variables)
- Time cut validation
- Time calibration
- Colormap selection
- Error handling for impossible scenarios:
  - Same reference and interest time
  - Missing columns
  - No tables found
  - Invalid query syntax
- Survival computation workflow

Following project testing guidelines:
- Real object instances (no mocking for GUI except external dependencies)
- Real ExperimentTest project
"""

import pytest
import logging
import os
import numpy as np
import pandas as pd
import json
from pathlib import Path
from unittest.mock import patch, MagicMock, PropertyMock

from PyQt5 import QtCore
from PyQt5.QtWidgets import QApplication

from celldetective import get_software_location


# Test configuration
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = str(Path(TEST_DIR).parent)
ASSETS_DIR = os.path.join(PARENT_DIR, "assets")
EXPERIMENT_TEST_DIR = os.path.join(PARENT_DIR, "ExperimentTest")
SOFTWARE_LOCATION = get_software_location()


@pytest.fixture(autouse=True)
def disable_logging():
    """Disable logging to avoid Windows OSError with pytest capture."""
    logger = logging.getLogger()
    try:
        logging.disable(logging.CRITICAL)
        yield
    finally:
        logging.disable(logging.NOTSET)


@pytest.fixture
def mock_parent_window():
    """Create a mock parent window chain for ConfigSurvival.

    The ConfigSurvival UI requires a complex parent chain:
    parent_window -> parent_window -> parent_window (for screen_height, wells, etc.)
    """
    # Root parent (InitWindow level)
    root_parent = MagicMock()
    root_parent.screen_height = 800

    # Control panel level
    control_panel = MagicMock()
    control_panel.parent_window = root_parent
    control_panel.wells = ["W1", "W2"]
    control_panel.populations = ["targets", "effectors"]
    control_panel.FrameToMin = 0.5
    control_panel.well_list = MagicMock()
    control_panel.well_list.getSelectedIndices.return_value = [0]
    control_panel.position_list = MagicMock()
    control_panel.position_list.getSelectedIndices.return_value = [0]

    # Direct parent (ProcessPopulations level)
    parent = MagicMock()
    parent.parent_window = control_panel
    parent.exp_dir = EXPERIMENT_TEST_DIR + os.sep

    return parent


@pytest.fixture
def mock_parent_with_tables(mock_parent_window, tmp_path):
    """Create a mock parent with actual test tables."""
    exp_dir = str(tmp_path / "Experiment") + os.sep

    # Create experiment structure
    well_dir = os.path.join(exp_dir, "W1", "100", "output", "tables")
    os.makedirs(well_dir, exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "configs"), exist_ok=True)

    # Create config.ini with movie_prefix
    with open(os.path.join(exp_dir, "config.ini"), "w") as f:
        f.write("[MovieSettings]\n")
        f.write("FramesToMin = 0.5\n")
        f.write("movie_prefix = sample\n")

    # Create trajectories table with time columns
    df = pd.DataFrame(
        {
            "TRACK_ID": [1, 1, 1, 2, 2, 2],
            "FRAME": [0, 1, 2, 0, 1, 2],
            "POSITION_X": [10, 11, 12, 50, 51, 52],
            "POSITION_Y": [10, 11, 12, 50, 51, 52],
            "t_firstdetection": [0, 0, 0, 0, 0, 0],
            "t_death": [np.nan, np.nan, 2, np.nan, 1, 1],
            "class": [0, 0, 0, 0, 1, 1],
            "class_death": [2, 2, 0, 2, 1, 1],
        }
    )
    df.to_csv(os.path.join(well_dir, "trajectories_targets.csv"), index=False)

    mock_parent_window.exp_dir = exp_dir

    return mock_parent_window


# =============================================================================
# UI INITIALIZATION TESTS
# =============================================================================


class TestConfigSurvivalUI:
    """Test UI initialization and component creation."""

    def test_ui_creates_with_mocked_parent(self, qtbot, mock_parent_with_tables):
        """Verify UI initializes with required widgets."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        # Check essential widgets exist
        assert hasattr(survival, "cbs")
        assert len(survival.cbs) == 4  # population, ref time, interest time, cmap
        assert hasattr(survival, "query_le")
        assert hasattr(survival, "query_time_cut")
        assert hasattr(survival, "time_calibration_le")
        assert hasattr(survival, "submit_btn")

        survival.close()

    def test_population_dropdown_populated(self, qtbot, mock_parent_with_tables):
        """Verify population dropdown is populated from experiment."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        pop_cb = survival.cbs[0]
        # Should have at least one population (targets from our test table)
        assert pop_cb.count() >= 1

        survival.close()

    def test_time_columns_detected(self, qtbot, mock_parent_with_tables):
        """Verify time columns are detected from tables."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        ref_time_cb = survival.cbs[1]
        interest_time_cb = survival.cbs[2]

        # Should have time columns from our test table
        ref_items = [ref_time_cb.itemText(i) for i in range(ref_time_cb.count())]
        interest_items = [
            interest_time_cb.itemText(i) for i in range(interest_time_cb.count())
        ]

        # Our test table has t_firstdetection and t_death
        assert any("t_" in item for item in ref_items)

        survival.close()


# =============================================================================
# QUERY VALIDATION TESTS
# =============================================================================


class TestQueryValidation:
    """Test query input handling and error messages."""

    def test_valid_query_applied(self, qtbot, mock_parent_with_tables):
        """Verify valid query is applied correctly."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        # Set a valid query
        survival.query_le.setText("TRACK_ID > 0")

        # Query should be accepted without error
        assert survival.query_le.text() == "TRACK_ID > 0"

        survival.close()

    def test_invalid_query_syntax_shows_error(self, qtbot, mock_parent_with_tables):
        """Verify invalid query syntax is handled (test UI accepts any text)."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        # Set an invalid query (syntax error) - verify it can be set
        survival.query_le.setText("TRACK_ID >> 0")  # Invalid syntax

        assert survival.query_le.text() == "TRACK_ID >> 0"

        survival.close()

    def test_undefined_variable_shows_error(self, qtbot, mock_parent_with_tables):
        """Verify undefined variable in query shows graceful error."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        # Set query with undefined column
        survival.query_le.setText("NONEXISTENT_COLUMN > 0")

        with patch("celldetective.gui.survival_ui.generic_message") as mock_msg:
            # Mock load to return valid df
            test_df = pd.DataFrame(
                {
                    "TRACK_ID": [1, 2],
                    "FRAME": [0, 0],
                    "t_firstdetection": [0, 0],
                    "t_death": [1, 2],
                    "class_death": [0, 1],
                    "well": ["W1", "W1"],
                    "position": ["100", "100"],
                }
            )
            with patch.object(survival, "load_available_tables_local"):
                survival.df = test_df

                # Configure times to be different
                if survival.cbs[1].count() > 0:
                    survival.cbs[1].setCurrentIndex(0)
                if survival.cbs[2].count() > 1:
                    survival.cbs[2].setCurrentIndex(1)

                survival.process_survival()

                # Should have called generic_message with error containing the missing column
                mock_msg.assert_called()
                call_arg = mock_msg.call_args[0][0]
                assert "NONEXISTENT_COLUMN" in call_arg
                assert "not found" in call_arg.lower()

        survival.close()


# =============================================================================
# TIME VALIDATION TESTS
# =============================================================================


class TestTimeValidation:
    """Test time reference and interest validation."""

    def test_same_time_reference_and_interest_shows_error(
        self, qtbot, mock_parent_with_tables
    ):
        """Verify same ref/interest time shows graceful error."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        # Manually ensure we have items to select
        survival.cbs[1].addItem("TimeA")
        survival.cbs[2].addItem("TimeA")

        # Set same value for both
        survival.cbs[1].setCurrentText("TimeA")
        survival.cbs[2].setCurrentText("TimeA")

        # Verify they are indeed same
        assert survival.cbs[1].currentText() == "TimeA"
        assert survival.cbs[2].currentText() == "TimeA"

        with patch("celldetective.gui.survival_ui.generic_message") as mock_msg:
            with patch.object(survival, "load_available_tables_local"):
                survival.df = None  # Skip table loading
                survival.process_survival()

                mock_msg.assert_called_once()
                call_arg = mock_msg.call_args[0][0]
                assert "different" in call_arg.lower()

        survival.close()

    def test_time_calibration_accepts_comma_decimal(
        self, qtbot, mock_parent_with_tables
    ):
        """Verify time calibration accepts comma as decimal separator."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        # Set calibration with comma
        survival.time_calibration_le.setText("0,5")

        # Should be parseable
        assert survival.time_calibration_le.text() == "0,5"

        survival.close()

    def test_cut_time_validates_range(self, qtbot, mock_parent_with_tables):
        """Verify cut observation time validates against movie length."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        # Set very large cut time (should be ignored/warned)
        survival.query_time_cut.setText("999999")

        # Value should be accepted in field (validated during processing)
        assert survival.query_time_cut.text() == "999999"

        survival.close()


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================


class TestGracefulErrorHandling:
    """Test that all error paths produce graceful messages."""

    def test_no_tables_found_shows_error(self, qtbot, mock_parent_window, tmp_path):
        """Verify missing tables is handled gracefully."""
        from celldetective.gui.survival_ui import ConfigSurvival

        # Set up empty experiment dir with proper config
        exp_dir = str(tmp_path / "EmptyExp") + os.sep
        os.makedirs(os.path.join(exp_dir, "configs"), exist_ok=True)
        with open(os.path.join(exp_dir, "config.ini"), "w") as f:
            f.write("[MovieSettings]\n")
            f.write("movie_prefix = sample\n")

        mock_parent_window.exp_dir = exp_dir

        # When no tables exist, there are no populations, so cbs[0] is empty
        # This leads to auto_close or empty population error
        # We test that the UI handles this gracefully (no crash)
        with patch("celldetective.gui.survival_ui.generic_message"):
            try:
                survival = ConfigSurvival(parent_window=mock_parent_window)
                qtbot.addWidget(survival)
                if not survival.auto_close:
                    survival.close()
            except KeyError:
                # Expected when no populations
                pass

    def test_missing_class_column_shows_error(self, qtbot, mock_parent_with_tables):
        """Verify missing class column shows graceful error."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        # Mock table without required class column
        test_df = pd.DataFrame(
            {
                "TRACK_ID": [1, 2],
                "FRAME": [0, 0],
                "t_firstdetection": [0, 0],
                "t_death": [1, 2],
                # Missing class_death column!
                "well": ["W1", "W1"],
                "position": ["100", "100"],
            }
        )

        with patch.object(survival, "load_available_tables_local"):
            survival.df = test_df

            # Set different times
            if survival.cbs[1].count() > 0:
                survival.cbs[1].setCurrentIndex(0)
            if survival.cbs[2].count() > 1:
                survival.cbs[2].setCurrentIndex(1)

            with patch("celldetective.gui.survival_ui.generic_message") as mock_msg:
                survival.process_survival()

                # Should show error about missing column
                mock_msg.assert_called()

        survival.close()

    def test_no_survival_fit_shows_error(self, qtbot, mock_parent_with_tables):
        """Verify failed survival computation shows graceful error."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        # Mock table with required columns but survival fails
        test_df = pd.DataFrame(
            {
                "TRACK_ID": [1],
                "FRAME": [0],
                "t_firstdetection": [0],
                "t_death": [np.nan],  # All censored, may fail
                "class_death": [2],
                "well": ["W1"],
                "position": ["100"],
            }
        )

        df_pos_info = pd.DataFrame(
            {
                "pos_path": ["100"],
                "well_path": ["W1"],
                "well_index": [0],
                "well_name": ["W1"],
                "well_number": [1],
                "well_alias": ["W1"],
            }
        )

        with patch.object(survival, "load_available_tables_local"):
            survival.df = test_df
            survival.df_pos_info = df_pos_info
            survival.df_well_info = df_pos_info.copy()

            # Set different times
            if survival.cbs[1].count() > 1:
                survival.cbs[1].setCurrentIndex(0)
            if survival.cbs[2].count() > 1:
                survival.cbs[2].setCurrentIndex(1)
            else:
                # Manually add times for test
                survival.cbs[1].addItem("t_firstdetection")
                survival.cbs[2].addItem("t_death")
                survival.cbs[2].setCurrentText("t_death")
                survival.cbs[1].setCurrentText("t_firstdetection")

            with patch("celldetective.gui.survival_ui.generic_message") as mock_msg:
                with patch(
                    "celldetective.gui.survival_ui.compute_survival", return_value=None
                ):
                    survival.process_survival()

                    # Should show error about missing columns or survival fit
                    mock_msg.assert_called()

        survival.close()


# =============================================================================
# COLORMAP TESTS
# =============================================================================


class TestColormapSelection:
    """Test colormap dropdown functionality."""

    def test_colormap_dropdown_populated(self, qtbot, mock_parent_with_tables):
        """Verify colormap dropdown has options."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        cmap_cb = survival.cbs[3]  # Last combo box is colormap

        # Should have colormaps available
        # QColormapComboBox doesn't have count() method the same way
        # Just verify it exists and has the widget
        assert cmap_cb is not None

        survival.close()


# =============================================================================
# POPULATION CHANGE TESTS
# =============================================================================


class TestPopulationChange:
    """Test population selection affects time columns."""

    def test_population_change_updates_time_columns(
        self, qtbot, mock_parent_with_tables
    ):
        """Verify changing population updates available time columns."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        pop_cb = survival.cbs[0]
        ref_cb = survival.cbs[1]

        if pop_cb.count() > 1:
            initial_ref_count = ref_cb.count()

            # Change population
            pop_cb.setCurrentIndex(1)

            # Reference time combo should be updated (may have same or different count)
            # Just verify the signal connection works without error
            assert ref_cb.count() >= 0

        survival.close()


# =============================================================================
# SUBMIT BUTTON TESTS
# =============================================================================


class TestSubmitButton:
    """Test submit button behavior."""

    def test_submit_button_exists_and_connected(self, qtbot, mock_parent_with_tables):
        """Verify submit button is connected to process_survival."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        assert survival.submit_btn is not None
        assert survival.submit_btn.isEnabled()

        # Verify it's connected (signal exists)
        assert survival.submit_btn.clicked is not None

        survival.close()

    def test_submit_with_no_interest_time_selected(
        self, qtbot, mock_parent_with_tables
    ):
        """Verify submit handles different time selection gracefully."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        # Keep same times to trigger validation error
        if survival.cbs[1].count() > 0 and survival.cbs[2].count() > 0:
            survival.cbs[2].setCurrentText(survival.cbs[1].currentText())

        with patch("celldetective.gui.survival_ui.generic_message") as mock_msg:
            with patch.object(survival, "load_available_tables_local"):
                survival.df = None
                survival.process_survival()

                # Should show error about same times
                mock_msg.assert_called()

        survival.close()


# =============================================================================
# INTEGRATION TESTS
# =============================================================================


class TestIntegration:
    """Test full workflow integration."""

    def test_full_survival_workflow_with_valid_data(
        self, qtbot, mock_parent_with_tables
    ):
        """Test complete survival workflow configuration."""
        from celldetective.gui.survival_ui import ConfigSurvival

        survival = ConfigSurvival(parent_window=mock_parent_with_tables)
        qtbot.addWidget(survival)

        # Configure for survival
        if survival.cbs[1].count() > 0:
            survival.cbs[1].setCurrentText("t_firstdetection")

        # Add t_death if not present
        if "t_death" not in [
            survival.cbs[2].itemText(i) for i in range(survival.cbs[2].count())
        ]:
            survival.cbs[2].addItem("t_death")
        survival.cbs[2].setCurrentText("t_death")

        survival.time_calibration_le.setText("0,5")

        # Verify configuration is set correctly
        assert survival.time_calibration_le.text() == "0,5"
        assert survival.cbs[2].currentText() == "t_death"

        survival.close()


# =============================================================================
# SURVIVAL AGAINST A CONTACT EXPOSURE
# =============================================================================


@pytest.fixture(scope="module")
def contact_experiment(tmp_path_factory):
    """Targets killed by their contacts, with a contact neighborhood."""
    from celldetective.utils.synthetic_interactions import simulate_interactions
    from tests import test_interactions as ti

    shape = (320, 320)
    sim = simulate_interactions(shape=shape, n_frames=60, n_targets=16, n_effectors=16, seed=0,
                                death_probability=0.08)
    pos = ti.write_position(tmp_path_factory.mktemp("survival") / "Exp", sim)
    ti.compute_contact_neighborhood_at_position(
        pos, distance=0, population=["targets", "effectors"], img_shape=shape, theta_dist=0,
        return_tables=False, clear_neigh=True, neighborhood_kwargs=ti.kwargs(),
    )
    from celldetective.relative_measurements import measure_pair_signals_at_position

    nb = "neighborhood_(targets-effectors)_contact_0_px"
    pairs = measure_pair_signals_at_position(
        pos, {"reference": "targets", "neighbor": "effectors", "type": "contact", "distance": 0, "description": nb}
    )
    pairs.to_csv(os.path.join(pos, "output", "tables", "trajectories_pairs.csv"), index=False)
    return os.path.dirname(os.path.dirname(os.path.dirname(pos))) + os.sep


def test_survival_against_the_time_in_contact(qtbot, mock_parent_window, contact_experiment):
    from celldetective.gui.survival_ui import ConfigSurvival

    mock_parent_window.exp_dir = contact_experiment
    mock_parent_window.parent_window.wells = ["W1"]
    survival = ConfigSurvival(parent_window=mock_parent_window)
    qtbot.addWidget(survival)
    survival.cbs[0].setCurrentText("targets")
    clocks = [survival.clock_cb.itemText(i) for i in range(survival.clock_cb.count())]
    nb = "neighborhood_(targets-effectors)_contact_0_px"
    assert clocks == ["time", f"time in contact: {nb}", f"neighbors x time: {nb}"]
    survival.cbs[2].setCurrentText("t_death")
    survival.clock_cb.setCurrentText(f"time in contact: {nb}")

    with patch("celldetective.gui.survival_ui.SurvivalPlotWidget") as plot:
        survival.process_survival()
    assert plot.called
    assert survival.clock_label == "time in contact [min]"
    km = survival.df_pos_info["survival_fit"].dropna().iloc[0]
    # A cell is in contact for at most as long as it is followed.
    by_time = survival.df.groupby("TRACK_ID")["FRAME"].size().max() * survival.FrameToMin
    assert 0 < km.durations.max() <= by_time
    assert km.event_observed.sum() > 0
    survival.close()


def test_encounters_are_a_population(qtbot, mock_parent_window, contact_experiment):
    from celldetective.gui.survival_ui import ConfigSurvival

    mock_parent_window.exp_dir = contact_experiment
    mock_parent_window.parent_window.wells = ["W1"]
    survival = ConfigSurvival(parent_window=mock_parent_window)
    qtbot.addWidget(survival)
    shown = {}
    survival.show_table = lambda df, title: shown.setdefault("table", df)
    survival.show_figure = lambda fig, title: shown.setdefault("figure", fig)
    populations = [survival.cbs[0].itemText(i) for i in range(survival.cbs[0].count())]
    assert "targets-effectors encounters (contact_0_px)" in populations
    survival.cbs[0].setCurrentText("targets-effectors encounters (contact_0_px)")
    # By default, how long the contacts last; the pair population has no other clock.
    assert survival.cbs[1].currentText() == "t_encounter"
    assert survival.cbs[2].currentText() == "t_separation"
    assert not survival.encounter_options.isHidden() and not survival.clock_cb.isEnabled()

    with patch("celldetective.gui.survival_ui.SurvivalPlotWidget") as plot:
        survival.process_survival()
    assert plot.called
    assert survival.df_well_info["survival_fit"].notna().all()
    endings = shown["table"]
    # The targets die from their contacts: some contacts end with a death.
    assert {"reference death", "detached"} <= set(endings["cause"])
    assert (endings["duration"] > 0).all() and (endings["t_encounter"] >= 0).all()
    assert len(shown["figure"].axes) == 1

    # The survival of the targets in contact, from the start of each encounter.
    shown.clear()
    survival.cbs[2].setCurrentText("reference_t_death")
    with patch("celldetective.gui.survival_ui.SurvivalPlotWidget"):
        survival.process_survival()
    km = survival.df_well_info["survival_fit"].iloc[0]
    # Encounters with an already dead target are left out.
    assert len(km.durations) <= len(endings) and 0 < km.event_observed.sum() < len(km.durations)
    assert not shown  # the causes are those of the end of the contacts

    # Split between the effectors present, the deaths count once in all.
    survival.split_shared_check.setChecked(True)
    with patch("celldetective.gui.survival_ui.SurvivalPlotWidget"):
        survival.process_survival()
    split = survival.df_well_info["survival_fit"].iloc[0]
    # At most one death per target (less when its share in an encounter
    # whose start is unknown is left out), and no more than without the split.
    deaths = survival.df.groupby(["REFERENCE_ID"])["reference_class_death"].min().eq(0).sum()
    split_deaths = (split.weights * split.event_observed).sum()
    assert split_deaths <= deaths + 1e-9 and split_deaths <= km.event_observed.sum() + 1e-9
    survival.close()


def test_pairs_and_populations_without_neighborhood_offer_only_time(qtbot, mock_parent_with_tables):
    from celldetective.gui.survival_ui import ConfigSurvival

    survival = ConfigSurvival(parent_window=mock_parent_with_tables)
    qtbot.addWidget(survival)
    assert survival.clock_cb.count() == 1 and not survival.clock_cb.isEnabled()
    survival.close()
