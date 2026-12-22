import os
from collections import OrderedDict
from typing import Optional, List, Tuple, Dict, Any, Union

import numpy as np
from PyQt5.QtCore import (
    Qt,
    QThread,
    QTimer,
    pyqtSignal,
    QMutex,
    QWaitCondition,
    QEvent,
)
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QAction,
    QLabel,
    QComboBox,
)
from fonticon_mdi6 import MDI6
from celldetective.gui.base.sliders import QLabeledSlider, QLabeledDoubleRangeSlider
from superqt.fonticon import icon
import matplotlib.gridspec as gridspec
import matplotlib.backend_bases

from celldetective.gui.base.components import (
    CelldetectiveWidget,
    ToolButton,
    generic_message,
)
from celldetective.gui.base.threads import (
    start_tracked,
    stop_thread,
    stop_when_destroyed,
)
from celldetective.gui.base.utils import center_window
from celldetective.utils.image_loaders import (
    check_movie_channels,
    count_movie_frames,
    _get_img_num_per_channel,
    load_frames,
)
from celldetective.utils.contrast import contrast_limits, interior_slices, value_range
from celldetective import get_logger

logger = get_logger(__name__)

# Clicks of the auto contrast button before it restores the full range.
AUTO_CONTRAST_STEPS = 3


def _intersect(a: slice, b: slice) -> slice:
    """Intersection of two slices with a start, a stop and no step."""
    return slice(max(a.start, b.start), min(a.stop, b.stop))


def read_frame(stack_path: str, img_num: int) -> np.ndarray:
    """One image of a stack on disk, as a 2D array."""
    return load_frames(img_num, stack_path, normalize_input=False)[:, :, 0]


def style_profile_axes(ax) -> None:
    """The look of the intensity profile under the image."""

    ax.set_facecolor("none")
    ax.set_xticks([])
    ax.set_ylabel("Intensity", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("black")
    ax.spines["left"].set_color("black")


class StackLoader(QThread):
    frame_loaded = pyqtSignal(int, int, np.ndarray)  # channel, frame_idx, image

    def __init__(
        self,
        stack_path: str,
        img_num_per_channel: np.ndarray,
        n_channels: int,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the StackLoader.

        Parameters
        ----------
        stack_path : str
            Path to the image stack.
        img_num_per_channel : numpy.ndarray
            Array of image numbers per channel.
        n_channels : int
            Number of channels.
        """
        super().__init__()
        self.stack_path = stack_path
        self.img_num_per_channel = img_num_per_channel
        self.n_channels = n_channels
        self.target_channel = 0
        self.priority_frame = 0
        self.cache_keys = set()
        self.running = True
        self.mutex = QMutex()
        self.condition = QWaitCondition()

    def update_priority(
        self, channel: int, frame: int, current_cache_keys: List[Any]
    ) -> None:
        """
        Update the loading priority.

        Parameters
        ----------
        channel : int
            Target channel.
        frame : int
            Target frame.
        current_cache_keys : list
            List of currently cached keys.
        """
        self.mutex.lock()
        self.target_channel = channel
        self.priority_frame = frame
        self.cache_keys = set(current_cache_keys)
        self.condition.wakeAll()
        self.mutex.unlock()

    def stop(self):
        """Request the loader thread to stop. Does NOT block; caller must call wait() explicitly."""
        self.mutex.lock()
        self.running = False
        self.condition.wakeAll()
        self.mutex.unlock()

    def run(self):
        """Run the loader thread."""
        while self.running:
            self.mutex.lock()
            if not self.running:
                self.mutex.unlock()
                break

            t_ch = self.target_channel
            p_frame = self.priority_frame
            keys_snapshot = list(self.cache_keys)
            self.mutex.unlock()

            # Check running flag again after releasing mutex
            if not self.running:
                break

            # Determine next frame to load
            # Strategy: look around priority frame
            frame_to_load = -1

            # Search radius
            radius = 10
            found = False

            # Check immediate neighbors first
            check_order = [p_frame]
            for r in range(1, radius + 1):
                check_order.append(p_frame + r)
                check_order.append(p_frame - r)

            # Determine max frames
            max_frames = self.img_num_per_channel.shape[1]

            for f in check_order:
                if 0 <= f < max_frames:
                    if (t_ch, f) not in keys_snapshot:
                        frame_to_load = f
                        found = True
                        break

            if found:
                # Check running before potentially slow I/O operation
                if not self.running:
                    break

                try:
                    img = read_frame(
                        self.stack_path, self.img_num_per_channel[t_ch, frame_to_load]
                    )

                    # Only emit if still running
                    if self.running:
                        self.frame_loaded.emit(t_ch, frame_to_load, img)

                    # Update snapshot locally to avoid reloading immediately in next loop
                    self.mutex.lock()
                    if self.running:
                        self.cache_keys.add((t_ch, frame_to_load))
                    self.mutex.unlock()

                except Exception as e:
                    # logger.debug(f"Error loading frame {frame_to_load}: {e}")
                    # Prepare to wait to avoid spin loop on error;
                    # use condition.wait so stop() can wake us immediately.
                    self.mutex.lock()
                    if self.running:
                        self.condition.wait(self.mutex, 50)
                    self.mutex.unlock()

            else:
                # If nothing to load, wait using the condition variable so that
                # stop() can wake us immediately instead of waiting out a sleep.
                self.mutex.lock()
                if not self.running:
                    self.mutex.unlock()
                    break
                # Wait up to 100 ms; woken early by condition.wakeAll() in stop()
                self.condition.wait(self.mutex, 100)
                self.mutex.unlock()


class StackVisualizer(CelldetectiveWidget):
    """
    A widget for visualizing image stacks with interactive sliders and channel selection.

    Parameters:
    - stack (numpy.ndarray or None): The stack of images.
    - stack_path (str or None): The path to the stack of images if provided as a file.
    - frame_slider (bool): Enable frame navigation slider.
    - contrast_slider (bool): Enable contrast adjustment slider.
    - channel_cb (bool): Enable channel selection dropdown.
    - channel_names (list or None): Names of the channels if `channel_cb` is True.
    - n_channels (int): Number of channels.
    - target_channel (int): Index of the target channel.
    - window_title (str): Title of the window.
    - PxToUm (float or None): Pixel to micrometer conversion factor.
    - background_color (str): Background color of the widget.
    - imshow_kwargs (dict): Additional keyword arguments for imshow function.

    Methods:
    - show(): Display the widget.
    - load_stack(): Load the stack of images.
    - locate_image_virtual(): Locate the stack of images if provided as a file.
    - generate_figure_canvas(): Generate the figure canvas for displaying images.
    - generate_channel_cb(): Generate the channel dropdown if enabled.
    - generate_contrast_slider(): Generate the contrast slider if enabled.
    - generate_frame_slider(): Generate the frame slider if enabled.
    - set_target_channel(value): Set the target channel.
    - change_contrast(value): Change contrast based on slider value.
    - set_channel_index(value): Set the channel index based on dropdown value.
    - change_frame(value): Change the displayed frame based on slider value.
    - closeEvent(event): Event handler for closing the widget.

    Notes:
    - This class provides a convenient interface for visualizing image stacks with frame navigation,
      contrast adjustment, and channel selection functionalities.
    """

    def __init__(
        self,
        stack: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
        stack_path: Optional[str] = None,
        frame_slider: bool = True,
        contrast_slider: bool = True,
        channel_cb: bool = True,
        channel_names: Optional[List[str]] = None,
        n_channels: int = 1,
        target_channel: int = 0,
        window_title: str = "StackVisualizer",
        PxToUm: float = 1.0,
        background_color: str = "white",
        imshow_kwargs: Optional[Dict[str, Any]] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the StackVisualizer.

        Parameters
        ----------
        stack : numpy.ndarray, optional
            The stack of images.
        stack_path : str, optional
            The path to the stack of images if provided as a file.
        frame_slider : bool, optional
            Enable frame navigation slider.
        contrast_slider : bool, optional
             Enable contrast adjustment slider.
        channel_cb : bool, optional
            Enable channel selection dropdown.
        channel_names : list, optional
            Names of the channels if `channel_cb` is True.
        n_channels : int, optional
            Number of channels.
        target_channel : int, optional
            Index of the target channel.
        window_title : str, optional
            Title of the window.
        PxToUm : float, optional
            Pixel to micrometer conversion factor.
        background_color : str, optional
            Background color of the widget.
        imshow_kwargs : dict, optional
            Additional keyword arguments for imshow function.
        """
        super().__init__()

        # Default mutable argument handling
        if imshow_kwargs is None:
            imshow_kwargs = {"cmap": "gray"}

        # self.setWindowTitle(window_title)
        self.window_title = window_title

        # LRU Cache for virtual mode
        self.frame_cache = OrderedDict()
        self.max_cache_size = 128
        self.current_time_index = 0

        self.stack = stack
        self.stack_path = stack_path
        self.create_frame_slider = frame_slider
        self.background_color = background_color
        self.create_contrast_slider = contrast_slider
        self.create_channel_cb = channel_cb
        self.n_channels = n_channels
        self.channel_names = channel_names
        self.target_channel = target_channel
        self.imshow_kwargs = imshow_kwargs
        self.PxToUm = PxToUm
        self.init_contrast = False
        self.channel_trigger = False
        self.roi_mode = False
        self.line_mode = False
        self.line_artist = None
        self.ax_profile = None
        # Range of the contrast slider, widened as frames are browsed.
        self._min = np.inf
        self._max = -np.inf

        self.loader_thread = None
        self.load_stack()
        self.generate_figure_canvas()
        if self.create_channel_cb:
            self.generate_channel_cb()
        if self.create_contrast_slider:
            self.generate_contrast_slider()
        if self.create_frame_slider:
            self.generate_frame_slider()

        self.line_color = "orange"
        self.line_artist = None
        self.ax_profile = None
        self.line_text = None
        self.background = None
        self.is_drawing_line = False
        self.generate_custom_tools()

        self.canvas.layout.setContentsMargins(15, 15, 15, 15)

        center_window(self)

    def generate_custom_tools(self):
        """Generate custom toolbar tools."""

        tools_layout = QHBoxLayout()
        tools_layout.setContentsMargins(15, 0, 15, 0)

        actions = self.canvas.toolbar.actions()

        # Create the action
        self.line_action = QAction(
            icon(MDI6.chart_line, color="black"), "Line Profile", self.canvas.toolbar
        )
        self.line_action.setCheckable(True)
        self.line_action.setToolTip("Draw a line to plot intensity profile.")
        self.line_action.triggered.connect(self.toggle_line_mode)

        # Lock Y-Axis Action
        self.lock_y_action = QAction(
            icon(MDI6.lock, color="black"), "Lock Y-Axis", self.canvas.toolbar
        )
        self.lock_y_action.setCheckable(True)
        self.lock_y_action.setToolTip(
            "Lock the Y-axis min/max values for the profile plot."
        )
        self.lock_y_action.setEnabled(False)  # Enable only when line mode is active

        target_action = None
        for action in actions:
            if "Zoom" in action.text() or "Pan" in action.text():
                target_action = action

        if target_action:
            insert_before = None
            for action in actions:
                if "Subplots" in action.text() or "Configure" in action.text():
                    insert_before = action
                    break

            if insert_before:
                self.canvas.toolbar.insertAction(insert_before, self.line_action)
                self.canvas.toolbar.insertAction(insert_before, self.lock_y_action)
            else:
                if len(actions) > 5:
                    self.canvas.toolbar.insertAction(actions[5], self.line_action)
                    self.canvas.toolbar.insertAction(actions[5], self.lock_y_action)
                else:
                    self.canvas.toolbar.addAction(self.line_action)
                    self.canvas.toolbar.addAction(self.lock_y_action)

        self.info_lbl = QLabel("")
        tools_layout.addWidget(self.info_lbl)

        self.canvas.layout.addLayout(tools_layout)

    def toggle_line_mode(self):
        """Toggle the line profile drawing mode."""

        if self.line_action.isChecked():

            self.line_mode = True
            self.lock_y_action.setEnabled(True)
            self.canvas.toolbar.mode = ""

            # Enable manual layout control to prevent tight_layout interference
            if hasattr(self.canvas, "manual_layout"):
                self.canvas.manual_layout = True

            # Connect events
            self.cid_press = self.fig.canvas.mpl_connect(
                "button_press_event", self.on_line_press
            )
            self.cid_move = self.fig.canvas.mpl_connect(
                "motion_notify_event", self.on_line_drag
            )
            self.cid_release = self.fig.canvas.mpl_connect(
                "button_release_event", self.on_line_release
            )

            # Save original position if not saved
            # if not hasattr(self, "ax_original_pos"):
            #     self.ax_original_pos = self.ax.get_position()

            # Disable tight_layout/layout engine to prevent fighting manual positioning
            if hasattr(self.fig, "set_layout_engine"):
                self.fig.set_layout_engine("none")
            else:
                self.fig.set_tight_layout(False)

            # Use GridSpec for robust layout
            # 2 rows: Main Image (top, ~75%), Profile (bottom, ~25%)
            # Add margins to ensure axis labels and text are visible
            gs = gridspec.GridSpec(
                2,
                1,
                height_ratios=[3, 1],
                hspace=0.05,
                left=0.1,
                right=0.9,
                bottom=0.05,
                top=1,
            )

            # Move main axes to top slot
            self.ax.set_subplotspec(gs[0])
            self.ax.set_position(gs[0].get_position(self.fig))

            # create profile axes as a subplot in the bottom slot
            if self.ax_profile is None:
                self.ax_profile = self.fig.add_subplot(gs[1])
            else:
                self.ax_profile.set_subplotspec(gs[1])
                self.ax_profile.set_position(gs[1].get_position(self.fig))

            self.ax_profile.set_visible(True)
            self.ax_profile.set_label("profile_axes")
            style_profile_axes(self.ax_profile)
            self.ax_profile.tick_params(axis="y", which="major", labelsize=8)
            self.ax_profile.set_xlabel("")

            # Update Toolbar Home State to match new layout BUT with full field of view
            # 1. Save current zoom
            current_xlim = self.ax.get_xlim()
            current_ylim = self.ax.get_ylim()

            # 2. Set limits to full extent (Home State)
            if hasattr(self, "im"):
                extent = self.im.get_extent()  # (left, right, bottom, top) or similar
                self.ax.set_xlim(extent[0], extent[1])
                self.ax.set_ylim(extent[2], extent[3])

            # 3. Reset Stack and save Home
            self.canvas.toolbar._nav_stack.clear()
            self.canvas.toolbar.push_current()

            # 4. Restore User Zoom
            self.ax.set_xlim(current_xlim)
            self.ax.set_ylim(current_ylim)

            # 5. Push restored zoom state so "Back"/"Forward" logic works from here?
            # Actually, if we just restore, we are "live" at a new state.
            # If we don't push, "Home" works. "Back" might not exist yet. That's fine.
            self.canvas.toolbar.push_current()

            self.canvas.draw()
        else:
            self.line_mode = False
            self.lock_y_action.setChecked(False)
            self.lock_y_action.setEnabled(False)

            # Disable manual layout control
            if hasattr(self.canvas, "manual_layout"):
                self.canvas.manual_layout = False

            self.disconnect_line_events()

            # Remove line artist
            if self.line_artist:
                self.line_artist.remove()
                self.line_artist = None

            if hasattr(self, "line_text") and self.line_text:
                self.line_text.remove()
                self.line_text = None

            # Remove profile axes and restore space
            if self.ax_profile is not None:
                self.ax_profile.remove()
                self.ax_profile = None

            # Restore original layout
            gs = gridspec.GridSpec(1, 1)
            self.ax.set_subplotspec(gs[0])
            # self.ax.set_position(gs[0].get_position(self.fig))
            self.fig.subplots_adjust(
                top=1, bottom=0, right=1, left=0, hspace=0, wspace=0
            )
            # self.ax.set_position(self.ax_original_pos) # tight layout should fix it

            # Re-enable tight_layout via standard resize event later or explicit call
            self.fig.tight_layout()

            # Reset Toolbar Stack for Standard View
            self.canvas.toolbar._nav_stack.clear()
            self.canvas.toolbar.push_current()

            self.canvas.draw()
            self.info_lbl.setText("")

    def disconnect_line_events(self) -> None:
        """Stop following the mouse for the line profile."""
        if hasattr(self, "cid_press"):
            for cid in (self.cid_press, self.cid_move, self.cid_release):
                self.fig.canvas.mpl_disconnect(cid)

    def on_line_press(self, event: matplotlib.backend_bases.MouseEvent) -> None:
        """
        Handle mouse press event for line drawing.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            The mouse event.
        """
        if event.inaxes != self.ax:
            return
        if self.canvas.toolbar.mode:
            return

        self.line_x = [event.xdata]
        self.line_y = [event.ydata]
        self.is_drawing_line = True

        # Initialize line artist if needed
        if self.line_artist is None:
            (self.line_artist,) = self.ax.plot(
                self.line_x,
                self.line_y,
                color=self.line_color,
                linestyle="-",
                linewidth=3,
            )
        else:
            self.line_artist.set_data(self.line_x, self.line_y)
            self.line_artist.set_visible(True)

        # Blitting setup
        self.line_artist.set_animated(True)
        self.canvas.draw()
        self.background = self.canvas.canvas.copy_from_bbox(self.ax.bbox)
        self.ax.draw_artist(self.line_artist)
        self.canvas.canvas.blit(self.ax.bbox)

    def on_line_drag(self, event: matplotlib.backend_bases.MouseEvent) -> None:
        """
        Handle mouse drag event for line drawing.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
             The mouse event.
        """
        if not getattr(self, "is_drawing_line", False) or event.inaxes != self.ax:
            return

        self.line_x = [self.line_x[0], event.xdata]
        self.line_y = [self.line_y[0], event.ydata]

        # Blitting update
        if self.background:
            self.canvas.canvas.restore_region(self.background)

        self.line_artist.set_data(self.line_x, self.line_y)
        self.ax.draw_artist(self.line_artist)
        self.canvas.canvas.blit(self.ax.bbox)

    def profile_sources(self) -> List[Tuple[np.ndarray, str]]:
        """The images whose intensity is profiled along the line, with their color."""

        # init_frame rather than the displayed array, which may be filtered.
        if getattr(self, "init_frame", None) is None:
            return []
        return [(self.init_frame, "black")]

    def update_profile(self):
        """Update the intensity profile plot."""
        if not self.line_mode or not hasattr(self, "line_x") or not self.line_x:
            return

        x0, y0 = self.line_x[0], self.line_y[0]
        x1, y1 = self.line_x[1], self.line_y[1]
        length_px = np.hypot(x1 - x0, y1 - y0)
        if length_px == 0:
            return

        sources = self.profile_sources()
        if not sources:
            return

        from scipy.ndimage import map_coordinates

        num_points = max(int(length_px), 2)
        coords = np.vstack(
            (np.linspace(y0, y1, num_points), np.linspace(x0, x1, num_points))
        )

        title_str = f"{round(length_px,2)} [px]"
        if self.PxToUm is not None:
            title_str += f" | {round(length_px*self.PxToUm,3)} [µm]"

        # Keep the y-axis if it is locked.
        current_ylim = None
        if self.lock_y_action.isChecked():
            current_ylim = self.ax_profile.get_ylim()

        # clear() removes the previous profile lines.
        self.ax_profile.clear()
        dist_axis = np.arange(num_points)
        for image, color in sources:
            profile = map_coordinates(image, coords, order=1, mode="nearest")
            self.ax_profile.plot(dist_axis, profile, color=color, linestyle="-")
        style_profile_axes(self.ax_profile)
        self.ax_profile.set_xlabel(title_str, fontsize=8)
        self.ax_profile.tick_params(axis="y", which="major", labelsize=6)

        self.fig.set_facecolor("none")

        if current_ylim:
            self.ax_profile.set_ylim(current_ylim)

        self.fig.canvas.draw_idle()

    def on_line_release(self, event: matplotlib.backend_bases.MouseEvent) -> None:
        """
        Handle mouse release event for line drawing.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            The mouse event.
        """
        if not getattr(self, "is_drawing_line", False):
            return
        self.is_drawing_line = False

        if event.inaxes != self.ax:
            return

        # Final update
        self.line_x = [self.line_x[0], event.xdata]
        self.line_y = [self.line_y[0], event.ydata]
        self.line_artist.set_data(self.line_x, self.line_y)

        # Finalize drawing (disable animation for persistence)
        self.line_artist.set_animated(False)
        self.background = None

        self.update_profile()
        self.canvas.canvas.draw_idle()

    def show(self):
        """Display the widget."""
        # Display the widget
        self.canvas.show()

    def load_stack(self):
        """Load the stack of images."""
        # Load the stack of images
        if self.stack is not None:
            if isinstance(self.stack, list):
                self.stack = np.asarray(self.stack)

            if self.stack.ndim == 3:
                # Assuming stack is (T, Y, X) -> convert to (T, Y, X, 1) for consistent 4D handling
                logger.info(
                    "StackVisualizer: 3D stack detected (T, Y, X). Adding channel axis."
                )
                self.stack = self.stack[:, :, :, np.newaxis]
                self.target_channel = 0

            self.mode = "direct"
            self.stack_length = len(self.stack)
            self.mid_time = self.stack_length // 2
            self.current_time_index = 0
            self.init_frame = self.stack[
                self.current_time_index, :, :, self.target_channel
            ]
            self.last_frame = self.stack[-1, :, :, self.target_channel]
        else:
            self.mode = "virtual"
            if not isinstance(self.stack_path, str):
                raise TypeError("stack_path must be a string.")
            if not self.stack_path.lower().endswith((".tif", ".tiff")):
                raise ValueError("stack_path must point to a .tif or .tiff file.")
            self.locate_image_virtual()

    def locate_image_virtual(self):
        """Locate virtual images."""
        # Locate the stack of images if provided as a file

        check_movie_channels(self.stack_path, self.n_channels, self.channel_names)
        self.stack_length = count_movie_frames(self.stack_path, self.n_channels)
        self.mid_time = self.stack_length // 2
        self.current_time_index = 0
        self.img_num_per_channel = _get_img_num_per_channel(
            np.arange(self.n_channels), self.stack_length, self.n_channels
        )

        # Initialize background loader
        self.loader_thread = StackLoader(
            self.stack_path, self.img_num_per_channel, self.n_channels
        )
        self.loader_thread.frame_loaded.connect(self.on_frame_loaded)
        # Tracked, not just started: the thread is unparented and this attribute
        # is its only other reference, so a widget that goes away without
        # `closeEvent` finishing would otherwise let it be finalized mid-run --
        # which aborts the process rather than raising.
        start_tracked(self.loader_thread)
        # `closeEvent` is the tidy path; this also covers a widget dropped or
        # deleted by Qt. The handler holds only the thread, never `self`.
        stop_when_destroyed(self, self.loader_thread)

        self.init_frame = self.read_frame(self.target_channel, self.current_time_index)
        self.last_frame = self.read_frame(self.target_channel, self.stack_length - 1)

    def read_frame(self, channel: int, frame: int) -> np.ndarray:
        """A frame of a channel of the stack on disk."""
        return read_frame(self.stack_path, self.img_num_per_channel[channel, frame])

    def add_centered_button(self, button, layout=None, margins=None) -> None:
        """Add a button to the bottom of the viewer (or to `layout`), centered."""

        hbox = QHBoxLayout()
        if margins is not None:
            hbox.setContentsMargins(*margins)
        hbox.addWidget(QLabel(""), 33)
        hbox.addWidget(button, 33)
        hbox.addWidget(QLabel(""), 33)
        (self.canvas.layout if layout is None else layout).addLayout(hbox)

    def labels_path_pattern(self, cell_type: str) -> str:
        """Glob pattern of the label images of a population, next to the movie."""
        from pathlib import Path

        return os.sep.join([str(Path(self.stack_path).parent.parent), f"labels_{cell_type}", "*.tif"])

    def load_labels(self) -> None:
        """The labels given, or else those on disk, read by ``locate_labels_virtual``."""

        if self.labels is not None:
            self.labels = self.check_labels(self.labels)
            self.label_mode = "direct"
            self.init_label = self.labels[self.mid_time, :, :]
        else:
            self.label_mode = "virtual"
            self.check_virtual_stack()
            self.locate_labels_virtual()

    def locate_labels_virtual(self) -> None:
        """Find the label images of ``cell_type`` on disk, by frame, and read the current one."""
        self.mask_paths = self.find_label_paths(self.cell_type)
        self.label_map = self.map_label_paths(self.mask_paths)
        self.init_label = self.read_label(self.current_time_index)

    @staticmethod
    def map_label_paths(paths) -> dict:
        """Frame index -> label image path, from the last number of each file name (0000 -> 0)."""
        import re
        from pathlib import Path

        label_map = {}
        for path in paths:
            numbers = re.findall(r"(\d+)", Path(path).stem)
            if numbers:
                label_map[int(numbers[-1])] = path
        return label_map

    def read_label(self, frame: int) -> np.ndarray:
        """The label image of a frame on disk, empty if the frame has none."""
        from tifffile import imread

        path = getattr(self, "label_map", {}).get(frame)
        if path is None:
            return np.zeros_like(self.init_frame)
        return imread(path)

    def find_label_paths(self, cell_type: str) -> List[str]:
        """
        The label images of a population for the stack on disk; an error box
        closes the viewer when there are none, once it is built (the labels
        are looked up while it is).
        """
        from glob import glob
        from natsort import natsorted

        paths = natsorted(glob(self.labels_path_pattern(cell_type)))
        if not paths:
            generic_message(
                "No labels were found for the selected cells. Abort.", msg_type="critical"
            )
            QTimer.singleShot(0, self.close)
        return paths

    def check_labels(self, labels) -> np.ndarray:
        """Labels given as an array, checked against the stack (TYX, as many frames)."""

        labels = np.asarray(labels)
        if labels.ndim != 3:
            raise ValueError("Wrong dimensions for the provided labels, expect TXY")
        if len(labels) != self.stack_length:
            raise ValueError("Labels length does not match stack length.")
        return labels

    def check_virtual_stack(self) -> None:
        """Without labels given, they are found next to a .tif stack on disk."""

        if not isinstance(self.stack_path, str):
            raise TypeError("stack_path must be a string.")
        if not self.stack_path.lower().endswith((".tif", ".tiff")):
            raise ValueError("stack_path must point to a .tif or .tiff file.")

    def generate_figure_canvas(self):
        """Generate the figure canvas."""

        # Kept for the contrast slider.
        self._initial_contrast = contrast_limits(self.init_frame)
        _, (p01, p99) = self._initial_contrast

        from matplotlib.figure import Figure
        from celldetective.gui.base.figure_canvas import FigureCanvas

        # Use a standalone Figure rather than plt.subplots(): pyplot registers
        # every figure it creates in a process-global manager (Gcf) and never
        # releases it, so each embedded viewer would leak its figure + Qt canvas
        # for the lifetime of the process. Across a test session that exhausts
        # Windows GDI/handles and corrupts the heap (access violation). A plain
        # Figure is owned only by this widget and is freed when it is destroyed.
        self.fig = Figure(figsize=(5, 5))
        self.ax = self.fig.add_subplot(111)

        self.fig.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
        self.ax.margins(0)
        self.fig.patch.set_alpha(0)
        self.canvas = FigureCanvas(self.fig, title=self.window_title, interactive=True)
        self.ax.clear()
        self.im = self.ax.imshow(
            self.init_frame,
            interpolation="none",
            zorder=0,
            vmin=p01,
            vmax=p99,
            **self.imshow_kwargs,
        )
        if self.PxToUm is not None:
            from matplotlib_scalebar.scalebar import ScaleBar

            scalebar = ScaleBar(
                self.PxToUm,
                "um",
                length_fraction=0.25,
                location="upper right",
                border_pad=0.4,
                box_alpha=0.95,
                color="white",
                box_color="black",
                font_properties={"weight": "bold", "size": 10},
            )
            self.ax.add_artist(scalebar)
        self.ax.axis("off")

    def generate_channel_cb(self):
        """Generate the channel selection combobox."""

        self.channel_cb = QComboBox()
        if self.channel_names is not None and len(self.channel_names) > 0:
            for name in self.channel_names:
                self.channel_cb.addItem(name)
        else:
            for i in range(self.n_channels):
                self.channel_cb.addItem(f"Channel {i}")
        # Show the channel on display, before the switch is wired to reload.
        if isinstance(self.target_channel, (int, np.integer)) and 0 <= self.target_channel < self.channel_cb.count():
            self.channel_cb.setCurrentIndex(int(self.target_channel))
        self.channel_cb.currentIndexChanged.connect(self.set_channel_index)

        layout = QHBoxLayout()
        layout.addWidget(QLabel("Channel: "), 15)
        layout.addWidget(self.channel_cb, 85)
        self.canvas.layout.addLayout(layout)

    def set_contrast_decimals(self):
        """Set the number of decimals for contrast slider."""
        from celldetective.utils.types import is_integer_array

        if is_integer_array(self.init_frame):
            self.contrast_decimals = 0
        else:
            self.contrast_decimals = 2

    def generate_contrast_slider(self):
        """Generate the contrast slider."""
        # Generate the contrast slider if enabled

        layout = QHBoxLayout()
        self.set_contrast_decimals()
        self.contrast_slider = QLabeledDoubleRangeSlider(Qt.Horizontal)
        (self._min, self._max), limits = self._initial_contrast
        self.contrast_slider.setRange(self._min, self._max)
        self.contrast_slider.setValue(limits)

        self.contrast_slider.setEdgeLabelMode(
            QLabeledDoubleRangeSlider.EdgeLabelMode.NoLabel
        )
        self.contrast_slider.setDecimals(self.contrast_decimals)

        self.contrast_slider.valueChanged.connect(self.change_contrast)

        self.auto_contrast_btn = ToolButton(
            MDI6.contrast_box,
            "Auto contrast: each click keeps the 1st-99th percentiles of the pixels\n"
            f"within the current contrast; the {AUTO_CONTRAST_STEPS + 1}th click restores the full range.",
        )
        self.auto_contrast_btn.clicked.connect(self.auto_contrast)
        self.auto_contrast_step = 0

        layout.addWidget(QLabel("Contrast: "), 15)
        layout.addWidget(self.contrast_slider, 80)
        layout.addWidget(self.auto_contrast_btn, 5)
        self.canvas.layout.addLayout(layout)

    def auto_contrast(self):
        """
        Refine the contrast iteratively, as the "Auto" button of Fiji.

        Each click sets the limits to the 1st and 99th percentiles of the finite pixels in view
        (the zoomed region, or the whole frame) that lie within the current limits, so outliers
        (e.g. diverging values of a background division) are peeled off step by step. The frame
        border is left out, as for the initial contrast. After ``AUTO_CONTRAST_STEPS`` clicks,
        the next one restores the full range of the frame, border included.
        """

        # The image displayed, which subclasses may filter (threshold and spot detection
        # previews): the contrast slider is in its intensities, not those of init_frame.
        frame = np.asarray(self.im.get_array(), dtype=float)
        restore = self.auto_contrast_step >= AUTO_CONTRAST_STEPS
        if restore:
            values = frame
        else:
            # The pixels in view, without the frame border unless the view lies within it.
            rows, cols = self.view_slices(frame)
            inner_rows, inner_cols = interior_slices(frame.shape)
            values = frame[_intersect(rows, inner_rows), _intersect(cols, inner_cols)]
            if not values.size:
                values = self.pixels_in_view(frame)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return

        if restore:
            limits = (values.min(), values.max())
        else:
            low, high = self.contrast_slider.value()
            within = values[(values >= low) & (values <= high)]
            if within.size == 0:
                within = values
            limits = tuple(np.percentile(within, [1, 99]))

        if limits[1] <= limits[0]:
            # Nothing to narrow (flat frame): leave the cycle where it is.
            return
        self.auto_contrast_step = 0 if restore else self.auto_contrast_step + 1
        range_min, range_max = self.contrast_slider.minimum(), self.contrast_slider.maximum()
        if limits[0] < range_min or limits[1] > range_max:
            # Kept as the range that browsing frames widens, or the next frame cuts it back.
            self._min, self._max = min(range_min, limits[0]), max(range_max, limits[1])
            self.contrast_slider.setRange(self._min, self._max)
        self.contrast_slider.setValue(limits)

    def view_slices(self, frame: np.ndarray) -> Tuple[slice, slice]:
        """
        Rows and columns of the frame shown by the axes, i.e. the zoomed region.

        Parameters
        ----------
        frame : numpy.ndarray
            2D image displayed in the axes.

        Returns
        -------
        tuple of slice
            The rows and columns in view, clipped to the frame (possibly empty).
        """
        ny, nx = frame.shape[:2]
        # Pixel i spans [i - 0.5, i + 0.5] in data coordinates.
        x0, x1 = sorted(self.ax.get_xlim())
        y0, y1 = sorted(self.ax.get_ylim())
        cols = slice(max(int(np.floor(x0 + 0.5)), 0), min(int(np.ceil(x1 + 0.5)), nx))
        rows = slice(max(int(np.floor(y0 + 0.5)), 0), min(int(np.ceil(y1 + 0.5)), ny))
        return rows, cols

    def pixels_in_view(self, frame: np.ndarray) -> np.ndarray:
        """
        Pixels of the frame shown by the axes, i.e. the zoomed region.

        Parameters
        ----------
        frame : numpy.ndarray
            2D image displayed in the axes.

        Returns
        -------
        numpy.ndarray
            The visible part of the frame, or the whole frame if none of it is in view.
        """
        view = frame[self.view_slices(frame)]
        return view if view.size else frame

    def generate_frame_slider(self):
        """Generate the frame slider."""
        # Generate the frame slider if enabled

        layout = QHBoxLayout()
        self.frame_slider = QLabeledSlider(Qt.Horizontal)
        self.frame_slider.setRange(0, self.stack_length - 1)
        self.frame_slider.setValue(self.current_time_index)
        self.frame_slider.valueChanged.connect(self.change_frame)
        layout.addWidget(QLabel("Time: "), 15)
        layout.addWidget(self.frame_slider, 85)
        self.canvas.layout.addLayout(layout)

    def set_target_channel(self, value: int) -> None:
        """
        Set the target channel.

        Parameters
        ----------
        value : int
            The channel index.
        """
        self.target_channel = value
        self.show_direct_frame()

    def show_direct_frame(self) -> None:
        """Show the current frame of the target channel of a stack in memory."""
        self.init_frame = self.stack[self.current_time_index, :, :, self.target_channel]
        self.im.set_data(self.init_frame)
        self.canvas.draw()
        self.update_profile()

    def change_contrast(self, value: Tuple[float, float]) -> None:
        """
        Change the contrast.

        Parameters
        ----------
        value : tuple
            The contrast limits (min, max).
        """
        # Change contrast based on slider value
        if not self.init_contrast:
            self.im.set_clim(vmin=value[0], vmax=value[1])
            self.canvas.draw()

    def set_channel_index(self, value: int) -> None:
        """
        Set the channel index.

        Parameters
        ----------
        value : int
            The channel index.
        """
        self.target_channel = value
        self.channel_trigger = True
        if self.create_frame_slider:
            self.change_frame_from_channel_switch(self.frame_slider.value())
        elif self.stack is not None and self.stack.ndim == 4:
            self.show_direct_frame()

    def change_frame_from_channel_switch(self, value: int) -> None:
        """
        Update frame when channel switches.

        Parameters
        ----------
        value : int
            The frame index.
        """
        # The new channel sets the range afresh.
        self._min = np.inf
        self._max = -np.inf
        self.change_frame(value)
        if self.channel_trigger:
            self.reset_contrast(self.init_frame)
            self.channel_trigger = False
            self.canvas.draw()

    def reset_contrast(self, image: np.ndarray) -> None:
        """
        Set the contrast, and the range of the contrast slider, from an image.

        Parameters
        ----------
        image : numpy.ndarray
            The image displayed, whose border is left out (see ``contrast_limits``).
        """
        (vmin, vmax), limits = contrast_limits(image)
        self.im.set_clim(*limits)
        if self.create_contrast_slider and hasattr(self, "contrast_slider"):
            self._min, self._max = vmin, vmax
            self.contrast_slider.setRange(vmin, vmax)
            self.contrast_slider.setValue(limits)
            self.auto_contrast_step = 0

    def change_frame(self, value: int) -> None:
        """
        Change the displayed frame.

        Parameters
        ----------
        value : int
            The frame index.
        """

        self.current_time_index = value

        # Update loader priority
        if self.mode == "virtual" and self.loader_thread:
            self.loader_thread.update_priority(
                self.target_channel, value, self.frame_cache.keys()
            )

        if self.mode == "direct":
            self.init_frame = self.stack[value, :, :, self.target_channel]

        elif self.mode == "virtual":
            cache_key = (self.target_channel, value)
            if cache_key in self.frame_cache:
                self.init_frame = self.frame_cache[cache_key]
                self.frame_cache.move_to_end(cache_key)  # Mark as recently used
            else:
                self.init_frame = self.read_frame(self.target_channel, value)
                self.cache_frame(cache_key, self.init_frame)

        if not hasattr(self, "im") or self.im is None:
            return

        self.im.set_data(self.init_frame)
        rescale_contrast = False

        curr_min, curr_max = value_range(self.init_frame)

        if curr_min < self._min:
            self._min = curr_min
            rescale_contrast = True
        if curr_max > self._max:
            self._max = curr_max
            rescale_contrast = True

        if (
            rescale_contrast
            # A channel switch then resets the range itself.
            and not self.channel_trigger
            and self.create_contrast_slider
            and hasattr(self, "contrast_slider")
        ):
            self.contrast_slider.setRange(self._min, self._max)
        self.canvas.canvas.draw_idle()
        self.update_profile()

    def cache_frame(self, key: Tuple[int, int], image: np.ndarray) -> None:
        """Keep a frame in the cache, forgetting the least recently used beyond its size."""
        self.frame_cache[key] = image
        if len(self.frame_cache) > self.max_cache_size:
            self.frame_cache.popitem(last=False)

    def on_frame_loaded(self, channel: int, frame: int, image: np.ndarray) -> None:
        """
        Callback from loader thread.

        Parameters
        ----------
        channel : int
            The channel index.
        frame : int
            The frame index.
        image : numpy.ndarray
            The loaded image.
        """
        cache_key = (channel, frame)
        if cache_key not in self.frame_cache:
            self.cache_frame(cache_key, image)

        # If this is the current frame (user might have scrolled while loading), update display?
        # Usually change_frame handles display. If we are waiting for this frame, we might want to refresh.
        if channel == self.target_channel and frame == self.current_time_index:
            # Refresh
            self.change_frame(self.current_time_index)

    def closeEvent(self, event: QEvent) -> None:
        """
        Handle the close event.

        Parameters
        ----------
        event : QEvent
            The close event.
        """
        from PyQt5.QtWidgets import QApplication

        # Disconnect matplotlib event handlers if line mode is still active.
        if getattr(self, "line_mode", False):
            try:
                self.disconnect_line_events()
            except Exception as e:
                logger.debug(f"Could not disconnect matplotlib events: {e}")

        if self.loader_thread:
            # Disconnect first so an in-flight queued emission cannot be
            # dispatched to a widget that is being torn down, then stop and
            # join. `stop_thread` never calls terminate(): on Windows that
            # leaves the thread's mutexes locked and aborts the process.
            stop_thread(
                self.loader_thread,
                timeout=5000,
                signals=(self.loader_thread.frame_loaded,),
            )

            # Drain anything that was already queued before the C++ objects go.
            QApplication.processEvents()

            self.loader_thread = None

        if hasattr(self, "frame_cache") and isinstance(self.frame_cache, OrderedDict):
            self.frame_cache.clear()
        try:
            self.canvas.close()
        except RuntimeError as e:
            logger.debug(f"Canvas already closed during cleanup: {e}")
        super().closeEvent(event)
