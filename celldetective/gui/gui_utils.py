import os

from PyQt5.QtWidgets import (
    QGridLayout,
    QMessageBox,
    QLineEdit,
    QVBoxLayout,
    QComboBox,
    QPushButton,
    QLabel,
    QHBoxLayout,
    QCheckBox,
    QFileDialog,
)
from PyQt5.QtCore import Qt, QSize, QAbstractTableModel
from PyQt5.QtGui import QBrush, QColor, QDoubleValidator, QIntValidator

from celldetective.gui.base.list_widget import ListWidget
from celldetective.gui.base.styles import DISABLED_INK, Styles
from celldetective.gui.base.components import CelldetectiveWidget, generic_message
from celldetective.gui.base.help_panel import HelpButton, open_help
from superqt.fonticon import icon
from fonticon_mdi6 import MDI6


from celldetective.gui.base.utils import center_window
from celldetective import get_software_location

from celldetective.filters import *
from os import sep
import json
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np

logger = logging.getLogger("celldetective")


class PreprocessingLayout(QVBoxLayout, Styles):
    """
    A widget that allows user to choose preprocessing filters for an image
    """

    def __init__(
        self,
        parent_window: Optional[Any] = None,
        apply_btn_option: bool = True,
        extra_widget: Optional[Any] = None,
        *args: Any,
        **kwargs: Any,
    ):
        """
        Initialize the PreprocessingLayout.

        Parameters
        ----------
        parent_window : QMainWindow, optional
            The parent window.
        apply_btn_option : bool, optional
            Whether to show the apply button. Default is True.
        extra_widget : QWidget, optional
            An extra widget to add to the layout.
        """
        super().__init__(*args, **kwargs)

        self.parent_window = parent_window
        self.apply_btn_option = apply_btn_option
        self.extra_widget = extra_widget
        self.generate_components()
        self.add_to_layout()

    def add_to_layout(self) -> None:
        """
        Add widgets to the layout.
        """

        self.setContentsMargins(20, 20, 20, 20)

        button_layout = QHBoxLayout()
        v_layout = QVBoxLayout()
        v_layout.addWidget(self.preprocess_lbl, alignment=Qt.AlignLeft)
        if self.extra_widget is not None:
            v_layout.addWidget(self.extra_widget, alignment=Qt.AlignLeft)

        button_layout.addLayout(v_layout, 85)
        button_layout.addWidget(self.delete_filter_btn, 5)
        button_layout.addWidget(self.add_filter_btn, 5)
        button_layout.addWidget(self.help_prefilter_btn, 5)
        self.addLayout(button_layout, 25)

        self.addWidget(self.list, 70)
        if self.apply_btn_option:
            self.addWidget(self.apply_btn, 5)

    def generate_components(self) -> None:
        """
        Generate and configure the UI components.
        """

        self.list = ListWidget(FilterChoice, [])

        self.preprocess_lbl = QLabel("Preprocessing")
        self.preprocess_lbl.setStyleSheet("font-weight: bold;")

        self.delete_filter_btn = QPushButton()
        self.delete_filter_btn.setStyleSheet(self.button_select_all)
        self.delete_filter_btn.setIcon(icon(MDI6.trash_can, color="black"))
        self.delete_filter_btn.setToolTip("Remove filter")
        self.delete_filter_btn.setIconSize(QSize(20, 20))
        self.delete_filter_btn.clicked.connect(self.list.removeSel)

        self.add_filter_btn = QPushButton()
        self.add_filter_btn.setStyleSheet(self.button_select_all)
        self.add_filter_btn.setIcon(icon(MDI6.filter_plus, color="black"))
        self.add_filter_btn.setToolTip("Add filter")
        self.add_filter_btn.setIconSize(QSize(20, 20))
        self.add_filter_btn.clicked.connect(self.list.addItem)

        self.help_prefilter_btn = HelpButton("Help me choose a prefilter")
        self.help_prefilter_btn.clicked.connect(self.help_prefilter)

        if self.apply_btn_option:
            self.apply_btn = QPushButton("Apply")
            self.apply_btn.setIcon(icon(MDI6.filter_cog_outline, color="white"))
            self.apply_btn.setIconSize(QSize(20, 20))
            self.apply_btn.setStyleSheet(self.button_style_sheet)
            self.apply_btn.clicked.connect(self.parent_window.preprocess_image)

    def help_prefilter(self) -> Optional[None]:
        """
        Helper for prefiltering strategy
        """

        open_help(
            "prefilter-for-segmentation.json",
            "Prefiltering before segmentation",
            docs_url="https://celldetective.readthedocs.io/en/latest/segment.html",
            phrasing="The suggested technique is to {suggestion}",
            parent=self,
        )


class PreprocessingLayout2(PreprocessingLayout):

    def __init__(
        self,
        fraction: int = 75,
        extra_widget: Optional[Any] = None,
        *args: Any,
        **kwargs: Any,
    ):
        """
        Initialize the PreprocessingLayout2.

        Parameters
        ----------
        fraction : int, optional
            The percentage width of the label. Default is 75.
        extra_widget : QWidget, optional
            An extra widget to add to the layout.
        """

        self.fraction = fraction
        super().__init__(
            apply_btn_option=False, extra_widget=extra_widget, *args, **kwargs
        )
        self.preprocess_lbl.setText("Preprocessing: ")
        self.preprocess_lbl.setStyleSheet("")
        self.setContentsMargins(0, 0, 0, 0)

    def add_to_layout(self) -> None:
        """
        Add widgets to the horizontal layout (compact version).
        """

        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(5)
        main_layout.setSpacing(5)

        main_layout.addWidget(self.preprocess_lbl, self.fraction, alignment=Qt.AlignTop)

        list_grid = QGridLayout()
        list_grid.addWidget(self.list, 0, 0, 2, 2)
        list_grid.addWidget(self.add_filter_btn, 0, 2, 1, 1)
        list_grid.addWidget(self.delete_filter_btn, 1, 2, 1, 1)

        if self.extra_widget is not None:
            list_grid.addWidget(self.extra_widget, 2, 0, 1, 3, alignment=Qt.AlignRight)

        main_layout.addLayout(list_grid, 100 - self.fraction)
        self.add_filter_btn.setFixedWidth(35)  # Ensure the button width is fixed
        self.delete_filter_btn.setFixedWidth(35)
        list_grid.setColumnStretch(2, 0)

        self.addLayout(main_layout)


class PandasModel(QAbstractTableModel):
    """
    from https://stackoverflow.com/questions/31475965/fastest-way-to-populate-qtableview-from-pandas-data-frame
    """

    def __init__(self, data: pd.DataFrame):
        """
        Initialize the PandasModel.

        Parameters
        ----------
        data : pandas.DataFrame
            The dataframe to display.
        """
        QAbstractTableModel.__init__(self)
        self._data = data
        self.colors = dict()
        # Read once: the model is replaced whenever the columns of the table
        # change, and asking pandas for the dtypes on every paint is slow.
        self._numeric = [
            pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype)
            for dtype in data.dtypes
        ]

    @staticmethod
    def format_value(value: Any) -> str:
        """
        Write a cell for display.

        Floats are written with six significant digits: the full precision of
        a measurement (``318.48084366072715``) made every column several times
        wider than its values need. The full value stays available as the
        tooltip of the cell and is what a copy puts on the clipboard.

        Parameters
        ----------
        value : Any
            The value of the cell.

        Returns
        -------
        str
            The text shown in the cell.
        """

        if isinstance(value, (float, np.floating)):
            if value != value:
                return "nan"
            return f"{value:.6g}"

        return str(value)

    @staticmethod
    def is_missing(value: Any) -> bool:
        """Tell whether a cell holds no value (NaN, None, NaT)."""

        if np.ndim(value) != 0:
            return False
        try:
            return bool(pd.isna(value))
        except (TypeError, ValueError):
            return False

    def rowCount(self, parent: Any = None) -> int:
        """
        Return the number of rows.

        Parameters
        ----------
        parent : QModelIndex, optional
            The parent index. Default is None.

        Returns
        -------
        int
            Number of rows.
        """
        return self._data.shape[0]

    def columnCount(self, parent: Any = None) -> int:
        """
        Return the number of columns.

        Parameters
        ----------
        parent : QModelIndex, optional
            The parent index. Default is None.

        Returns
        -------
        int
            Number of columns.
        """
        return self._data.shape[1]

    def data(self, index: Any, role: int = Qt.DisplayRole) -> Any:
        """
        Return the data for the given index and role.

        Parameters
        ----------
        index : QModelIndex
            The index of the item.
        role : int, optional
            The role for which data is requested. Default is Qt.DisplayRole.

        Returns
        -------
        Any
            The data for the item.
        """
        if not index.isValid():
            return None

        row, column = index.row(), index.column()

        if role == Qt.DisplayRole:
            return self.format_value(self._data.iloc[row, column])
        if role in (Qt.EditRole, Qt.ToolTipRole):
            return str(self._data.iloc[row, column])
        if role == Qt.BackgroundRole:
            return self.colors.get((row, column))
        if role == Qt.TextAlignmentRole:
            numeric = column < len(self._numeric) and self._numeric[column]
            return int((Qt.AlignRight if numeric else Qt.AlignLeft) | Qt.AlignVCenter)
        if role == Qt.ForegroundRole:
            color = self.colors.get((row, column))
            if color is not None:
                # Text written on a colored cell (the p-value and effect size
                # tables) turns white on the dark shades to stay readable.
                shade = QColor(color.color() if isinstance(color, QBrush) else color)
                if shade.lightnessF() < 0.5:
                    return QBrush(QColor(Qt.white))
                return None
            if self.is_missing(self._data.iloc[row, column]):
                return QBrush(QColor(DISABLED_INK))
        return None

    def headerData(self, rowcol: int, orientation: int, role: int) -> Any:
        """
        Return the header data for the given row/column and orientation.

        Parameters
        ----------
        rowcol : int
            The row or column index.
        orientation : Qt.Orientation
            The orientation (Horizontal or Vertical).
        role : int
            The role.

        Returns
        -------
        Any
            The header data.
        """
        if orientation == Qt.Horizontal and role in (Qt.DisplayRole, Qt.ToolTipRole):
            # The tooltip gives back a name cut by a narrow column.
            return self._data.columns[rowcol]
        if orientation == Qt.Vertical and role == Qt.DisplayRole:
            return self._data.index[rowcol]
        return None

    def change_color(self, row: int, column: int, color: Any) -> None:
        """
        Change the background color of a specific cell.

        Parameters
        ----------
        row : int
            The row index.
        column : int
            The column index.
        color : QColor
            The new background color.
        """
        ix = self.index(row, column)
        self.colors[(row, column)] = color
        self.dataChanged.emit(ix, ix, (Qt.BackgroundRole,))


class GenericOpColWidget(CelldetectiveWidget):

    def __init__(
        self,
        parent_window: Any,
        column: Optional[str] = None,
        title: str = "",
    ):
        """
        Initialize the GenericOpColWidget.

        Parameters
        ----------
        parent_window : QMainWindow
            The parent window.
        column : str, optional
            The initial column selection.
        title : str, optional
            The window title.
        """

        super().__init__()

        self.parent_window = parent_window
        self.column = column
        self.title = title

        self.setWindowTitle(self.title)
        # Create the QComboBox and add some items

        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(30, 30, 30, 30)

        self.sublayout = QVBoxLayout()

        self.measurements_cb = QComboBox()
        self.measurements_cb.addItems(list(self.parent_window.data.columns))
        if self.column is not None:
            idx = self.measurements_cb.findText(self.column)
            self.measurements_cb.setCurrentIndex(idx)

        measurement_layout = QHBoxLayout()
        measurement_layout.addWidget(QLabel("measurements: "), 25)
        measurement_layout.addWidget(self.measurements_cb, 75)
        self.sublayout.addLayout(measurement_layout)

        self.layout.addLayout(self.sublayout)

        self.submit_btn = QPushButton("Compute")
        self.submit_btn.setStyleSheet(self.button_style_sheet)
        self.submit_btn.clicked.connect(self.launch_operation)
        self.layout.addWidget(self.submit_btn, 30)

        self.setAttribute(Qt.WA_DeleteOnClose)
        center_window(self)

    def launch_operation(self) -> None:
        """
        Execute the operation and update the table model.
        """

        self.compute()
        self.parent_window.model = PandasModel(self.parent_window.data)
        self.parent_window.table_view.setModel(self.parent_window.model)
        self.close()

    def compute(self) -> None:
        """
        Perform the computation. Should be overridden by subclasses.
        """
        pass


class QuickSliderLayout(QHBoxLayout):
    """
    A layout class that combines a QLabel and a QSlider in a horizontal box layout.

    This layout provides a convenient way to include a slider with an optional label and configurable
    parameters such as range, precision, and step size. It allows for both integer and decimal step values,
    making it versatile for different types of input adjustments.

    Parameters
    ----------
    label : str, optional
            The label to be displayed next to the slider (default is None).
    slider : QSlider
            The slider widget to be added to the layout.
    layout_ratio : tuple of float, optional
            Defines the width ratio between the label and the slider in the layout. The first element is the
            ratio for the label, and the second is for the slider (default is (0.25, 0.75)).
    slider_initial_value : int or float, optional
            The initial value to set for the slider (default is 1).
    slider_range : tuple of int or float, optional
            A tuple specifying the minimum and maximum values for the slider (default is (0, 1)).
    slider_tooltip : str, optional
            Tooltip text to display when hovering over the slider (default is None).
    decimal_option : bool, optional
            If True, the slider allows decimal values with a specified precision (default is True).
    precision : float, optional
            The step size for the slider when `decimal_option` is enabled (default is 1.0E-03).

    Attributes
    ----------
    qlabel : QLabel
            The label widget that displays the provided label text (only if `label` is provided).
    slider : QSlider
            The slider widget that allows the user to select a value.
    """

    def __init__(
        self,
        label: Optional[str] = None,
        slider: Optional[Any] = None,
        layout_ratio: Tuple[float, float] = (0.25, 0.75),
        slider_initial_value: Union[int, float, Tuple[float, float]] = 1,
        slider_range: Tuple[Union[int, float], Union[int, float]] = (0, 1),
        slider_tooltip: Optional[str] = None,
        decimal_option: bool = True,
        precision: float = 3,
        *args: Any,
    ):
        """
        Initialize the QuickSliderLayout.

        Parameters
        ----------
        label : str, optional
            The label to be displayed next to the slider (default is None).
        slider : QSlider, optional
            The slider widget to be added to the layout.
        layout_ratio : tuple of float, optional
            Defines the width ratio between the label and the slider in the layout. The first element is the
            ratio for the label, and the second is for the slider (default is (0.25, 0.75)).
        slider_initial_value : int or float or tuple of float, optional
            The initial value to set for the slider (default is 1).
        slider_range : tuple of int or float, optional
            A tuple specifying the minimum and maximum values for the slider (default is (0, 1)).
        slider_tooltip : str, optional
            Tooltip text to display when hovering over the slider (default is None).
        decimal_option : bool, optional
            If True, the slider allows decimal values with a specified precision (default is True).
        precision : float, optional
            The step size for the slider when `decimal_option` is enabled (default is 3).
        *args : tuple
            Additional positional arguments passed to the parent `QHBoxLayout`.
        """
        super().__init__(*args)

        if label is not None and isinstance(label, str):
            self.qlabel = QLabel(label)
            self.addWidget(self.qlabel, int(100 * layout_ratio[0]))

        self.slider = slider
        self.slider.setOrientation(Qt.Horizontal)
        if decimal_option:
            self.slider.setSingleStep(1.0 * (10 ** (-precision)))
            self.slider.setTickInterval(1.0 * (10 ** (-precision)))
            self.slider.setDecimals(precision)
        else:
            self.slider.setSingleStep(1)
            self.slider.setTickInterval(1)

        self.slider.setRange(*slider_range)
        self.slider.setValue(slider_initial_value)
        if isinstance(slider_tooltip, str):
            self.slider.setToolTip(slider_tooltip)

        self.addWidget(self.slider, int(100 * layout_ratio[1]))


class ExportPlotBtn(QPushButton, Styles):
    """
    A custom QPushButton widget for exporting a matplotlib figure.

    This class combines a QPushButton with functionality to export a given matplotlib
    figure (`fig`) to an image file. The button includes an icon and a tooltip for easy
    user interaction. When clicked, a file dialog is opened allowing the user to specify
    the location and file format to save the plot.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
            The matplotlib figure object to be exported.
    export_dir : str, optional
            The default directory where the file will be saved. If not provided, the current
            working directory will be used.
    *args : tuple
            Additional positional arguments passed to the parent `QPushButton` constructor.
    **kwargs : dict
            Additional keyword arguments passed to the parent `QPushButton` constructor.

    Attributes
    ----------
    fig : matplotlib.figure.Figure
            The figure that will be saved when the button is clicked.
    export_dir : str or None
            The default directory where the file dialog will initially point when saving the image.

    Methods
    -------
    save_plot():
            Opens a file dialog to choose the file name and location for saving the figure.
            The figure is then saved in the specified format and location.
    """

    def __init__(
        self,
        fig: Any,
        export_dir: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ):
        """
        Initialize the ExportPlotBtn.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
            The matplotlib figure object to be exported.
        export_dir : str, optional
            The default directory where the file will be saved. If not provided, the current
            working directory will be used.
        *args : tuple
            Additional positional arguments passed to the parent `QPushButton` constructor.
        **kwargs : dict
            Additional keyword arguments passed to the parent `QPushButton` constructor.
        """

        super().__init__()

        self.export_dir = export_dir
        self.fig = fig

        self.setText("")
        self.setIcon(icon(MDI6.content_save, color="black"))
        self.setStyleSheet(self.button_select_all)
        self.setToolTip("Export figure.")
        self.setIconSize(QSize(20, 20))
        self.clicked.connect(self.save_plot)

    def save_plot(self) -> None:
        """
        Opens a file dialog for the user to specify the location and name to save the plot.

        If the user selects a file, the figure is saved with tight layout and 300 DPI resolution.
        Supported formats include PNG, JPG, SVG, and XPM.
        """

        if self.export_dir is not None:
            guess_dir = self.export_dir + sep + "plot.png"
        else:
            guess_dir = "plot.png"
        fileName, _ = QFileDialog.getSaveFileName(
            self, "Save Image", guess_dir, "Images (*.png *.xpm *.jpg *.svg)"
        )  # , options=options
        if fileName:
            self.fig.tight_layout()
            self.fig.savefig(fileName, bbox_inches="tight", dpi=300)


class FilterChoice(CelldetectiveWidget):

    def __init__(self, parent_window: Any):
        """
        Initialize the FilterChoice widget.

        Parameters
        ----------
        parent_window : QMainWindow
            The parent window.
        """

        super().__init__()
        self.parent_window = parent_window
        self.setWindowTitle("Add filter")
        # Create the QComboBox and add some items
        center_window(self)

        self.default_params = {
            "gauss_filter": {"sigma": 2},
            "median_filter": {"size": 4},
            "maximum_filter": {"size": 4},
            "minimum_filter": {"size": 4},
            "percentile_filter": {"percentile": 99, "size": 4},
            "variance_filter": {"size": 4},
            "std_filter": {"size": 4},
            "laplace_filter": None,
            "abs_filter": None,
            "ln_filter": None,
            "invert_filter": {"value": 65535},
            "subtract_filter": {"value": 1},
            "dog_filter": {"blob_size": 30},
            "log_filter": {"blob_size": 30},
            "tophat_filter": {"size": 4, "connectivity": 4},
            "otsu_filter": None,
            "multiotsu_filter": {"classes": 3},
            "local_filter": {"block_size": 73, "method": "mean", "offset": 0},
            "niblack_filter": {"window_size": 15, "k": 0.2},
            # 'sauvola_filter': {'window_size': 15, 'k': 0.2}
        }

        layout = QVBoxLayout(self)
        self.combo_box = QComboBox(self)
        self.combo_box.addItems(list(self.default_params.keys()))
        self.combo_box.currentTextChanged.connect(self.update_arguments)
        layout.addWidget(self.combo_box)

        self.floatValidator = QDoubleValidator()
        self.arguments_le = [QLineEdit() for i in range(3)]
        for i in range(3):
            self.arguments_le[i].setValidator(self.floatValidator)

        self.arguments_labels = [QLabel("") for i in range(3)]
        for i in range(2):
            hbox = QHBoxLayout()
            hbox.addWidget(self.arguments_labels[i], 40)
            hbox.addWidget(self.arguments_le[i], 60)
            layout.addLayout(hbox)

        self.add_btn = QPushButton("Add")
        self.add_btn.setStyleSheet(self.button_style_sheet)
        self.add_btn.clicked.connect(self.add_current_feature)
        layout.addWidget(self.add_btn)

        self.combo_box.setCurrentIndex(0)
        self.update_arguments()
        center_window(self)

    def add_current_feature(self) -> None:
        """
        Add the selected filter and its arguments to the processing list.
        """

        filtername = self.combo_box.currentText()
        filter_instructions = [filtername.split("_")[0]]
        for a in self.arguments_le:

            arg = a.text().replace(",", ".")
            arg_num = arg

            if (arg != "") and arg_num.replace(".", "").replace(",", "").isnumeric():
                num = float(arg)
                if num.is_integer():
                    num = int(num)
                filter_instructions.append(num)
            elif arg != "":
                filter_instructions.append(arg)

        logger.info(f"You added filter {filter_instructions}.")

        # Update items BEFORE adding to widget to ensure signals pick up the new state
        self.parent_window.items.append(filter_instructions)
        self.parent_window.list_widget.addItems([filtername])
        self.close()

    def update_arguments(self) -> None:
        """
        Update the argument fields based on the selected filter.
        """

        selected_filter = self.combo_box.currentText()
        arguments = self.default_params[selected_filter]
        if arguments is not None:
            args = list(arguments.keys())
            for i in range(len(args)):
                self.arguments_labels[i].setEnabled(True)
                self.arguments_le[i].setEnabled(True)

                self.arguments_labels[i].setText(args[i])
                self.arguments_le[i].setText(str(arguments[args[i]]))

            if len(args) < 2:
                for i in range(len(args), 2):
                    self.arguments_labels[i].setEnabled(False)
                    self.arguments_labels[i].setText("")
                    self.arguments_le[i].setEnabled(False)
        else:
            for i in range(2):
                self.arguments_labels[i].setEnabled(False)
                self.arguments_le[i].setEnabled(False)
                self.arguments_labels[i].setText("")


class OperationChoice(CelldetectiveWidget):
    """
    Mini window to select an operation from numpy to apply on the ROI.

    """

    def __init__(self, parent_window: Any):
        """
        Initialize the OperationChoice widget.

        Parameters
        ----------
        parent_window : QMainWindow
            The parent window.
        """
        super().__init__()
        self.parent_window = parent_window
        self.setWindowTitle("Add feature")
        # Create the QComboBox and add some items
        self.combo_box = QComboBox(self)
        center_window(self)

        self.combo_box.addItems(
            [
                "mean",
                "median",
                "average",
                "std",
                "var",
                "nanmedian",
                "nanmean",
                "nanstd",
                "nanvar",
            ]
        )

        self.add_btn = QPushButton("Add")
        self.add_btn.clicked.connect(self.add_current_feature)

        # Create the layout
        layout = QVBoxLayout(self)
        layout.addWidget(self.combo_box)
        layout.addWidget(self.add_btn)

    def add_current_feature(self) -> None:
        """
        Add the selected operation to the list.
        """
        filtername = self.combo_box.currentText()
        self.parent_window.list_widget.addItems([filtername])
        self.close()


class GeometryChoice(CelldetectiveWidget, Styles):

    def __init__(self, parent_window: Any):
        """
        Initialize the GeometryChoice widget.

        Parameters
        ----------
        parent_window : QMainWindow
            The parent window.
        """

        super().__init__()
        self.parent_window = parent_window
        self.setWindowTitle("Set distances")
        center_window(self)

        # Create the QComboBox and add some items

        self.dist_label = QLabel("Distance [px]: ")
        self.dist_le = QLineEdit("10")

        self.dist_outer_label = QLabel("Max distance [px]")
        self.dist_outer_le = QLineEdit("100")
        self.outer_to_hide = [self.dist_outer_le, self.dist_outer_label]

        self.outer_btn = QCheckBox("outer distance")
        self.outer_btn.clicked.connect(self.activate_outer_value)

        self.add_btn = QPushButton("Add")
        self.add_btn.clicked.connect(self.add_current_feature)
        self.add_btn.setStyleSheet(self.button_style_sheet)

        # Create the layout
        layout = QVBoxLayout(self)
        dist_layout = QHBoxLayout()
        dist_layout.addWidget(self.dist_label, 30)
        dist_layout.addWidget(self.dist_le, 70)

        self.dist_outer_layout = QHBoxLayout()
        self.dist_outer_layout.addWidget(self.dist_outer_label, 30)
        self.dist_outer_layout.addWidget(self.dist_outer_le, 70)

        layout.addLayout(dist_layout)
        layout.addLayout(self.dist_outer_layout)
        layout.addWidget(self.outer_btn)
        layout.addWidget(self.add_btn)

        for el in self.outer_to_hide:
            el.hide()

    def activate_outer_value(self) -> None:
        """
        Toggle the visibility of the outer distance input fields.
        """
        if self.outer_btn.isChecked():
            self.dist_label.setText("Min distance [px]: ")
            for el in self.outer_to_hide:
                el.show()
        else:
            self.dist_label.setText("Distance [px]: ")
            for el in self.outer_to_hide:
                el.hide()

    def add_current_feature(self) -> None:
        """
        Add the selected distance(s) to the list.
        """

        value = self.dist_le.text()
        if self.outer_btn.isChecked():
            value2 = self.dist_outer_le.text()
            values = [f"({value},{value2})"]
        else:
            values = [value]
        self.parent_window.list_widget.addItems(values)
        self.close()


class DistanceChoice(CelldetectiveWidget):

    def __init__(self, parent_window: Any):
        """
        Initialize the DistanceChoice widget.

        Parameters
        ----------
        parent_window : QMainWindow
            The parent window.
        """
        super().__init__()
        self.parent_window = parent_window
        self.setWindowTitle("Set distances")
        self.floatValidator = QDoubleValidator()
        center_window(self)

        # Create the QComboBox and add some items

        self.dist_label = QLabel("Distance [px]: ")
        self.dist_le = QLineEdit("10")
        self.dist_le.setValidator(self.floatValidator)

        self.add_btn = QPushButton("Add")
        self.add_btn.clicked.connect(self.add_current_feature)

        # Create the layout
        layout = QVBoxLayout(self)
        dist_layout = QHBoxLayout()
        dist_layout.addWidget(self.dist_label, 30)
        dist_layout.addWidget(self.dist_le, 70)

        layout.addLayout(dist_layout)
        layout.addWidget(self.add_btn)

    def add_current_feature(self) -> None:
        """
        Add the selected distance to the list.
        """
        value = self.dist_le.text().replace(",", ".")
        values = [value]
        self.parent_window.list_widget.addItems(values)
        self.close()


class NumberLineEdit(QLineEdit):
    """
    Number field, read with a comma or a dot as decimal separator.

    Optional by default: an empty field reads as None. Subclasses set ``OPTIONAL`` to False
    for a value that is required, and ``LOWER_BOUND`` for one that must be above a bound.

    Parameters
    ----------
    *args, **kwargs
        Passed to :class:`QLineEdit` (e.g. the parent widget).
    tooltip : str, optional
        Tooltip of the field, keyword only.
    invalid : str, optional
        Warning shown by :meth:`value_or_warn` for an invalid value, keyword only.
    """

    INVALID = "The value must be a number, or empty."
    # Whether an empty field is valid, read as None.
    OPTIONAL = True
    # Values must be strictly above it, if set.
    LOWER_BOUND: Optional[float] = None

    def __init__(
        self,
        *args: Any,
        tooltip: Optional[str] = None,
        invalid: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if invalid:
            self.INVALID = invalid
        validator = QDoubleValidator()
        if self.LOWER_BOUND is not None:
            validator.setBottom(self.LOWER_BOUND)
        self.setValidator(validator)
        if tooltip:
            self.setToolTip(tooltip)

    def value(self) -> Optional[float]:
        """
        Read the value.

        Returns
        -------
        float or None
            The value, or None when the field is empty and ``OPTIONAL``.

        Raises
        ------
        ValueError
            If the field is not a valid number, e.g. an intermediate input such as ``"1e"``
            that the validator lets through, a value not above ``LOWER_BOUND``, or an empty
            field that is not ``OPTIONAL``.
        """
        text = self.text().strip().replace(",", ".")
        if not text:
            if self.OPTIONAL:
                return None
            raise ValueError(self.INVALID)
        value = self._parse(text)
        if self.LOWER_BOUND is not None and value <= self.LOWER_BOUND:
            raise ValueError(self.INVALID)
        return value

    def _parse(self, text: str) -> float:
        """Convert the text, decimal separator already a dot; raise ValueError if invalid."""
        return float(text)

    def value_or_warn(self) -> Tuple[bool, Optional[float]]:
        """
        Read the value, with a warning if it is invalid.

        Returns
        -------
        tuple of (bool, float or None)
            Whether the field is valid, and the value (None when the field is empty).
        """
        try:
            return True, self.value()
        except ValueError:
            generic_message(self.INVALID, "warning")
            return False, None

    def value_or_none(self) -> Optional[float]:
        """The value, or None when the field is empty or invalid."""
        try:
            return self.value()
        except ValueError:
            return None


class RadiusLineEdit(NumberLineEdit):
    """Optional radius in pixels of a disk centred on the image, empty for the full frame."""

    INVALID = "The radius must be a strictly positive number, or empty for the full frame."
    LOWER_BOUND = 0.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.setPlaceholderText("full frame")


class CameraOffsetLineEdit(NumberLineEdit):
    """
    Camera black level of the background corrections, 0 by default.

    A subtraction cancels it, so a layout disables the field when it has no effect. A disabled
    field reads as None, whatever it holds.
    """

    INVALID = "The offset must be a number, or empty."

    def __init__(self, *args, **kwargs) -> None:
        super().__init__("0", *args, **kwargs)
        self.setPlaceholderText("camera black level")
        self.setToolTip(
            "Camera black level, taken off the image and the background.\n"
            "Only used by a division: a subtraction cancels it."
        )

    def value(self) -> Optional[float]:
        """
        Read the value.

        Returns
        -------
        float or None
            The value, or None if the field is disabled or empty.

        Raises
        ------
        ValueError
            If the field is enabled and does not hold a valid number.
        """
        if not self.isEnabled():
            return None
        return super().value()


class ThresholdLineEdit(NumberLineEdit):
    """
    A custom QLineEdit widget to manage and validate threshold values.

    This class extends QLineEdit to input and manage threshold values (either float or int),
    with optional validation and interaction with connected QPushButtons. The widget can
    validate the input and enable/disable buttons based on whether a valid threshold is set.

    Parameters
    ----------
    init_value : float or int, optional
            The initial threshold value to display in the input field (default is 2.0).
    connected_buttons : QPushButton or list of QPushButton, optional
            QPushButton(s) that should be enabled/disabled based on the validity of the threshold
            value (default is None).
    placeholder : str, optional
            Placeholder text to show when no value is entered in the input field
            (default is 'px > thresh are masked').
    value_type : str, optional
            Specifies the type of threshold value, either 'float' or 'int' (default is 'float').

    Methods
    -------
    enable_btn():
            Enables or disables connected QPushButtons based on the validity of the threshold value.
    set_threshold(value):
            Sets the input field to the given threshold value.
    get_threshold(show_warning=True):
            Retrieves the current threshold value from the input field, returning it as a float or int.
            If invalid, optionally displays a warning dialog.

    Example
    -------
    >>> threshold_input = ThresholdLineEdit(init_value=5, value_type='int')
    >>> print(threshold_input.get_threshold())
    5
    """

    INVALID = "Please set a valid threshold value."
    OPTIONAL = False

    def __init__(
        self,
        init_value: Union[float, int] = 2.0,
        connected_buttons: Optional[Union[Any, List[Any]]] = None,
        placeholder: str = "px > thresh are masked",
        value_type: str = "float",
        *args: Any,
        bottom: Optional[float] = None,
    ):
        """
        Initialize the ThresholdLineEdit.

        Parameters
        ----------
        init_value : float or int, optional
            The initial threshold value to display in the input field (default is 2.0).
        connected_buttons : QPushButton or list of QPushButton, optional
            QPushButton(s) that should be enabled/disabled based on the validity of the threshold
            value (default is None).
        placeholder : str, optional
            Placeholder text to show when no value is entered in the input field
            (default is 'px > thresh are masked').
        value_type : str, optional
            Specifies the type of threshold value, either 'float' or 'int' (default is 'float').
        *args : tuple
            Additional positional arguments passed to the parent `QLineEdit`.
        bottom : float, optional
            Lowest value the field will accept, for a quantity that cannot go
            below it. Keyword-only, and `None` by default so the field takes any
            number as before. Qt keeps a value under the bottom out of the field
            but still lets the bottom itself and a blank field stand, so a
            quantity that must be strictly greater has to be checked again when
            the value is read.
        """
        super().__init__(*args)

        self.init_value = init_value
        self.value_type = value_type
        self.connected_buttons = connected_buttons
        self.setPlaceholderText(placeholder)

        if self.value_type == "float":
            validator = QDoubleValidator()
        else:
            self.init_value = int(self.init_value)
            validator = QIntValidator()
        # Only kept out by the validator: unlike ``LOWER_BOUND``, the bottom itself is valid.
        if bottom is not None:
            validator.setBottom(bottom)
        self.setValidator(validator)

        if self.connected_buttons is not None:
            self.textChanged.connect(self.enable_btn)
        self.set_threshold(self.init_value)

    def enable_btn(self) -> None:
        """
        Enable or disable connected QPushButtons based on the threshold value.

        If the current threshold value is valid, the connected buttons will be enabled.
        If the value is invalid or empty, the buttons will be disabled.
        """

        thresh = self.get_threshold(show_warning=False)
        if isinstance(self.connected_buttons, QPushButton):
            cbs = [self.connected_buttons]
        else:
            cbs = self.connected_buttons

        if thresh is None:
            for c in cbs:
                c.setEnabled(False)
        else:
            for c in cbs:
                c.setEnabled(True)

    def set_threshold(self, value: Union[float, int]) -> None:
        """
        Set the input field to the specified threshold value.

        Parameters
        ----------
        value : float or int
                The value to set in the input field.
        """

        try:
            self.setText(str(value).replace(".", ","))
        except Exception:
            pass  # value is not representable as string

    def get_threshold(self, show_warning: bool = True) -> Optional[Union[float, int]]:
        """
        Retrieve the current threshold value from the input field.

        Converts the value to a float or int based on the `value_type` attribute. If the value
        is invalid and `show_warning` is True, a warning dialog is shown.

        Parameters
        ----------
        show_warning : bool, optional
                If True, show a warning dialog if the value is invalid (default is True).

        Returns
        -------
        float or int or None
                The threshold value as a float or int, or None if the value is invalid.
        """

        if show_warning:
            return self.value_or_warn()[1]
        return self.value_or_none()

    def _parse(self, text: str) -> Union[float, int]:
        return float(text) if self.value_type == "float" else int(text)


def color_from_status(status: int, recently_modified: bool = False) -> str:
    """
    Returns a color string based on the status and modification state.

    Parameters
    ----------
    status : int
        The status code (0, 1, 2, or others).
    recently_modified : bool, optional
        Whether the item was recently modified. Default is False.

    Returns
    -------
    str
        Color string (e.g., 'tab:blue', 'yellow', 'k').
    """
    if not recently_modified:
        if status == 0:
            return "tab:blue"
        elif status == 1:
            return "tab:red"
        elif status == 2:
            return "yellow"
        else:
            return "k"
    else:
        if status == 0:
            return "tab:cyan"
        elif status == 1:
            return "tab:orange"
        elif status == 2:
            return "tab:olive"
        else:
            return "k"


def color_from_state(
    state: Union[List[Any], np.ndarray], recently_modified: bool = False
) -> Dict[Any, Any]:
    """
    Generate a color map based on unique values in the provided state array.

    This function creates a mapping between the unique values found in the `state` array
    and colors from the `tab10` colormap in Matplotlib. A special condition is applied
    to the value `99`, which is assigned the color black ('k').

    Parameters
    ----------
    state : array-like
            An array or list of state values to be used for generating the color map.
    recently_modified : bool, optional
            Whether the item was recently modified. Default is False.

    Returns
    -------
    dict
            A dictionary where the keys are the unique state values from the `state` array,
            and the values are the corresponding colors from Matplotlib's `tab10` colormap.
            The value `99` is mapped to the color black ('k').

    Notes
    -----
    - Matplotlib's `tab10` colormap is used for values other than `99`.
    """

    unique_values = np.unique(state)
    color_map = {}
    for value in unique_values:

        try:
            if np.isnan(value):
                value = "nan"
                color_map[value] = "k"
                continue
        except TypeError:
            pass

        if value == 0:
            color_map[value] = "tab:blue"
        elif value == 1:
            color_map[value] = "tab:red"
        elif value == 99:
            color_map[value] = "k"
        else:
            import matplotlib.pyplot as plt

            if isinstance(value, (int, float, np.number)):
                idx = value
            else:
                idx = hash(str(value)) % 20
            color_map[value] = plt.cm.tab20(idx / 20.0)

    return color_map


def color_from_class(cclass: int, recently_modified: bool = False) -> str:
    """
    Returns a color string based on the class and modification state.

    Parameters
    ----------
    cclass : int
        The class code.
    recently_modified : bool, optional
        Whether the item was recently modified. Default is False.

    Returns
    -------
    str
        Color string.
    """
    if not recently_modified:
        if cclass == 0:
            return "tab:red"
        elif cclass == 1:
            return "tab:blue"
        elif cclass == 2:
            return "yellow"
        else:
            return "k"
    else:
        if cclass == 0:
            return "tab:orange"
        elif cclass == 1:
            return "tab:cyan"
        elif cclass == 2:
            return "tab:olive"
        else:
            return "k"


class ChannelChoice(CelldetectiveWidget):

    def __init__(self, parent_window: Any):
        """
        Initialize the ChannelChoice widget.

        Parameters
        ----------
        parent_window : QMainWindow
            The parent window.
        """
        super().__init__()
        self.parent_window = parent_window
        # self.channel_names = channel_names
        self.setWindowTitle("Choose target channel")
        # Create the QComboBox and add some items
        self.combo_box = QComboBox(self)
        center_window(self)

        channels = parent_window.channel_names

        self.combo_box.addItems(channels)

        self.add_btn = QPushButton("Add")
        self.add_btn.clicked.connect(self.add_current_channel)

        # Create the layout
        layout = QVBoxLayout(self)
        layout.addWidget(self.combo_box)
        layout.addWidget(self.add_btn)

    def add_current_channel(self) -> None:
        """
        Add the selected channel to the list.
        """
        filtername = self.combo_box.currentText()
        self.parent_window.list_widget.addItems([filtername])
        self.close()



def labeled_row(label: str, widget, tooltip: Optional[str] = None) -> QHBoxLayout:
    """A settings row: the label on a third of the width, the widget on the rest."""
    row = QHBoxLayout()
    lbl = QLabel(label)
    if tooltip:
        lbl.setToolTip(tooltip)
        widget.setToolTip(tooltip)
    row.addWidget(lbl, 33)
    row.addWidget(widget, 66)
    return row


def style_axes(ax, axis: str = "both") -> None:
    """The look of the plots of an analysis: no top or right spine, a light grid behind the data."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=axis, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def path_name(path) -> str:
    """The last component of the path of a well or a position, with or without a trailing separator."""
    return os.path.basename(str(path).rstrip("/\\"))


class SelectedTables:
    """
    The tables of a population, on the wells and positions selected in the
    control panel. The widget needs ``exp_dir`` and ``control``, that panel.
    """

    def tables_of(self, population: str) -> List[str]:
        from glob import glob

        return glob(self.exp_dir + os.sep.join(["W*", "*", "output", "tables", f"trajectories_{population}.csv"]))

    def selection(self) -> dict:
        """The arguments of `load_experiment_tables` for the selected wells and positions."""
        return {
            "experiment": self.exp_dir,
            "well_option": self.control.well_list.getSelectedIndices(),
            "position_option": self.control.position_list.getSelectedIndices(),
        }

    def load(self, population: str) -> Optional[pd.DataFrame]:
        from celldetective.utils.data_loaders import load_experiment_tables

        return load_experiment_tables(population=population, **self.selection())


class ResultWindows:
    """
    Show the tables and figures of an analysis, each in its own window, kept
    in ``self.windows`` while it is open. The widget needs ``exp_dir``, where
    the figures are exported.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.windows = []

    def run_analysis(self, analysis: Callable, title: str, **options) -> Any:
        """
        Run an analysis of `celldetective.processes.analyses` in its own
        process, behind a progress window with a cancel button: the interface
        stays responsive. Returns its result, None if it was cancelled or if
        it failed (the progress window then says why).
        """
        from celldetective.gui.workers import GenericProgressWindow
        from celldetective.processes.analyses import AnalysisProcess

        self.job = GenericProgressWindow(
            AnalysisProcess,
            parent_window=self,
            title=title,
            process_args={"analysis": analysis, "options": options},
        )
        self.job.exec_()
        # The finished window must not hold on to the tables.
        output, self.job.output = self.job.output, None
        return output

    def _keep(self, window) -> None:
        self.windows.append(window)
        # A closed window must not hold on to its tables.
        window.destroyed.connect(lambda: self.windows.remove(window))

    def show_table(self, df: pd.DataFrame, title: str) -> None:
        from celldetective.gui.tableUI import TableUI

        table = TableUI(df, title, plot_mode="static", collapse_tracks_option=False)
        table.show()
        self._keep(table)

    def show_figure(self, fig, title: str) -> None:
        from celldetective.gui.base.figure_canvas import FigureCanvas

        canvas = FigureCanvas(fig, title=title, interactive=True)
        canvas.layout.addWidget(ExportPlotBtn(fig, export_dir=self.exp_dir), alignment=Qt.AlignRight)
        canvas.show()
        center_window(canvas)
        self._keep(canvas)
