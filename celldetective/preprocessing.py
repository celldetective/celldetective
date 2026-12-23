"""
Preprocessing Module
====================

This module provides tools for image preprocessing, focusing on background estimation and correction.
It enables the creation of flat-field corrections and background subtraction models to improve image quality for downstream analysis.

Key Features
------------
-   **Background Estimation**: Methods to estimate background from time-series or tiled acquisitions.
-   **Background Correction**: Applies estimated backgrounds to image stacks (subtraction or division).
-   **Surface Fitting**: Functions to fit 2D surfaces (planes, paraboloids) to image data, useful for uneven illumination correction.

Main Functions
--------------
-   `estimate_background_per_condition`: Generates background images for experimental conditions.
-   `correct_background_model_free`: Master function to apply background correction to an experiment.
-   `apply_background_to_stack`: Applies a specific background image to a single image stack.
-   `fit_plane`: Fits a plane model to an image, optionally excluding specific regions.

Notes
-----
The module relies heavily on the directory structure and configuration files of the experiment to locate and process images.
"""

from typing import List, Optional, Union, Callable, Any, Dict, Literal
import numpy as np
import os
from celldetective.utils.image_loaders import (
    auto_load_number_of_frames,
    load_frames,
    _get_img_num_per_channel,
)
from celldetective.utils.image_cleaning import interpolate_nan
from celldetective.utils.experiment import (
    get_experiment_wells,
    extract_well_name_and_number,
    extract_position_name,
    get_config,
    interpret_wells_and_positions,
    get_position_movie_path,
    get_positions_in_well,
)
from celldetective.utils.image_transforms import (
    estimate_unreliable_edge,
    unpad,
    threshold_image,
)
from celldetective.utils.parsing import (
    config_section_to_dict,
    _extract_channel_indices_from_config,
    _extract_nbr_channels_from_config,
)
from contextlib import nullcontext
from gc import collect
from itertools import chain
from tqdm import tqdm
from celldetective import get_logger
from celldetective.log_manager import positionlogger

logger = get_logger(__name__)

# Prefix of the stacks that the corrections write, and that a chain or a re-run recognizes.
CORRECTED_PREFIX = "Corrected"


def _log_preprocessing_step(pos_path: str, correction_type: str, params: Dict[str, Any]) -> None:
    """
    Record the preprocessing parameters in a position-level log.

    Preprocessing (background correction) is common to every population analysis, so its
    parameters are recorded in a dedicated position-level log (``log_preprocessing.txt``)
    rather than in the population-specific ``log_{mode}.txt`` files. The parameters are
    emitted through the integrated ``celldetective`` logger; the :func:`positionlogger`
    context manager routes those records into the position folder for the duration of the
    call. A logging failure never aborts the correction itself.

    Parameters
    ----------
    pos_path : str
        Path to the position folder.
    correction_type : str
        The kind of correction applied (e.g. "model-free", "model", "offset").
    params : dict
        The parameters that define the correction.
    """

    try:
        with positionlogger(pos_path, filename="log_preprocessing.txt"):
            logger.info(f"PREPROCESS - correction_type: {correction_type}")
            for key, value in params.items():
                logger.info(f"PREPROCESS - {key}: {value}")
    except OSError as e:
        logger.warning(f"Could not write preprocessing log for {pos_path}: {e}")


def _correction_inputs(
    experiment: str, target_channel: str, movie_prefix: Optional[str]
):
    """
    Read the experiment settings shared by the per-position corrections.

    Returns
    -------
    tuple
        ``(len_movie, movie_prefix, channel_index, nbr_channels)``: the configured movie length,
        the movie prefix (``movie_prefix`` if given, else the configured one), the index of
        ``target_channel`` and the number of channels.
    """
    config = get_config(experiment)
    movie_settings = config_section_to_dict(config, "MovieSettings")
    if movie_prefix is None:
        movie_prefix = movie_settings["movie_prefix"]
    channel_index = _extract_channel_indices_from_config(config, [target_channel])[0]
    return (
        float(movie_settings["len_movie"]),
        movie_prefix,
        channel_index,
        _extract_nbr_channels_from_config(config),
    )


def _iter_wells(
    experiment: str,
    well_option,
    position_option,
    progress_callback: Optional[Callable] = None,
    show_progress: bool = True,
):
    """
    Yield ``(well_index, well_path, positions)`` for each selected well of an experiment.

    ``positions`` are the selected positions of the well. The well progress is reported before
    and after each well, including when the caller skips the rest of a well with ``continue``.
    """
    wells = get_experiment_wells(experiment)
    well_indices, position_indices = interpret_wells_and_positions(
        experiment, well_option, position_option
    )
    total = len(well_indices)
    for k, well_path in enumerate(tqdm(wells[well_indices], disable=not show_progress)):
        if progress_callback:
            progress_callback(level="well", iter=k, total=total)
        yield well_indices[k], well_path, _selected_positions(well_path, position_indices)
        if progress_callback:
            progress_callback(level="well", iter=k + 1, total=total)


def _selected_positions(well_path: str, position_indices) -> np.ndarray:
    """
    Positions of a well at ``position_indices`` (None for all of them).

    Wells can hold different numbers of positions: an index past the end of this well is left
    out with a warning, so that it does not stop the correction of the other wells.
    """
    positions = get_positions_in_well(well_path)
    if position_indices is None:
        return positions
    indices = np.atleast_1d(position_indices).astype(int)
    missing = indices >= len(positions)
    if np.any(missing):
        logger.warning(
            f"Well {extract_well_name_and_number(well_path)[0]} holds {len(positions)} "
            f"position(s): positions {sorted(indices[missing].tolist())} "
            "do not exist there and are skipped..."
        )
    return positions[indices[~missing]]


class UnfittableBackgroundError(ValueError):
    """Too few background pixels are left in a frame to fit a background surface."""


def _output_path(stack_path: str, prefix: Optional[str]) -> str:
    """Stack a correction writes from ``stack_path``: ``<prefix>_<file>``, or itself if None."""
    path, file = os.path.split(stack_path)
    return os.sep.join([path, file if prefix is None else "_".join([prefix, file])])


def _configured_movie_prefix(experiment: str) -> str:
    """Movie prefix of the experiment configuration."""
    return config_section_to_dict(get_config(experiment), "MovieSettings")["movie_prefix"]


def already_corrected_movies(
    experiment: str,
    well_option: Union[str, int, List[Union[str, int]]] = "*",
    position_option: Union[str, int, List[Union[str, int]]] = "*",
) -> List[tuple]:
    """
    Find the movies a correction would read although a previous correction wrote them.

    This happens when the movie prefix selects the corrected stacks: an empty prefix takes
    any stack, and a guide asks to set the prefix to ``Corrected_`` once the movies are
    corrected. A new correction then applies on top of the previous one.

    Parameters
    ----------
    experiment : str
        Path to the experiment.
    well_option, position_option : str, int, or list of int, optional
        Selection of wells and positions, as in the corrections. Defaults to all.

    Returns
    -------
    list of tuple
        ``(stack_path, output_name)`` for each such movie: the stack that would be read, and
        the name of the stack that would be written next to it.
    """
    return [
        (stack_path, os.path.basename(_output_path(stack_path, CORRECTED_PREFIX)))
        for _, stack_path in _selected_movies(experiment, well_option, position_option)
        if os.path.basename(stack_path).startswith(f"{CORRECTED_PREFIX}_")
    ]


def first_step_outputs(
    experiment: str,
    well_option: Union[str, int, List[Union[str, int]]] = "*",
    position_option: Union[str, int, List[Union[str, int]]] = "*",
) -> Dict[str, str]:
    """
    Stack that the first correction of a chain will write for each selected position.

    To be read before the first correction runs: its output can then match the movie prefix.

    Parameters
    ----------
    experiment : str
        Path to the experiment.
    well_option, position_option : str, int, or list of int, optional
        Selection of wells and positions, as in the corrections. Defaults to all.

    Returns
    -------
    dict
        The path of the stack for each position that holds a movie, to pass as ``source_stacks``
        to the next corrections of the chain.
    """
    return {
        str(position): _output_path(stack_path, CORRECTED_PREFIX)
        for position, stack_path in _selected_movies(
            experiment, well_option, position_option
        )
    }


def _selected_movies(experiment: str, well_option, position_option):
    """Yield ``(position, stack_path)`` for each selected position holding a movie."""
    movie_prefix = _configured_movie_prefix(experiment)
    for _, _, positions in _iter_wells(
        experiment, well_option, position_option, show_progress=False
    ):
        for position in positions:
            stack_path = get_position_movie_path(position, prefix=movie_prefix)
            if stack_path is not None:
                yield position, stack_path


def _position_stack(
    position: str, movie_prefix: Optional[str], source_stacks: Optional[Dict[str, str]]
) -> Optional[str]:
    """Stack to read for a position: its ``source_stacks`` entry in a chain, else by prefix."""
    if source_stacks is None:
        return get_position_movie_path(position, prefix=movie_prefix)
    stack_path = source_stacks.get(str(position))
    return stack_path if stack_path is not None and os.path.exists(stack_path) else None


def _check_operation(operation: str) -> None:
    """Refuse a background correction operation that does not exist."""
    if operation not in ("divide", "subtract"):
        raise ValueError(
            f"Unknown operation {operation!r}: it must be 'divide' or 'subtract'."
        )


def _iter_movies(
    positions,
    movie_prefix: Optional[str],
    len_movie: float,
    progress_callback: Optional[Callable] = None,
    show_progress: bool = True,
    stage: str = "correcting",
    source_stacks: Optional[Dict[str, str]] = None,
):
    """
    Yield ``(pos_path, stack_path, stack_length)`` for each position that holds a movie.

    ``stack_length`` is read from the movie, or ``len_movie`` if it cannot be. Positions without
    a movie are skipped with a warning. The position progress is reported, under ``stage``, once
    each position is done. ``source_stacks`` gives the stack of each position in a chain of
    corrections, instead of ``movie_prefix``.
    """
    total = len(positions)
    for pidx, pos_path in enumerate(tqdm(positions, disable=not show_progress)):
        stack_path = _position_stack(pos_path, movie_prefix, source_stacks)
        if stack_path is None:
            logger.warning(f"No stack could be found in {pos_path}... Skip...")
        else:
            stack_length = auto_load_number_of_frames(stack_path)
            yield pos_path, stack_path, (
                len_movie if stack_length is None else stack_length
            )
        if progress_callback:
            progress_callback(
                level="position", iter=pidx, total=total, stage=stage
            )


def _write_frames(
    frames,
    n_frames: int,
    stack_path: str,
    prefix: Optional[str],
    export: bool,
    return_stacks: bool,
) -> Optional[np.ndarray]:
    """
    Export and/or collect the corrected frames of a stack, one frame in memory at a time.

    Parameters
    ----------
    frames : iterable of numpy.ndarray
        Corrected ``(Y, X, C)`` frames, in temporal order.
    n_frames : int
        Number of frames in ``frames``.
    stack_path : str
        Source stack. The frames are written next to it as ``<prefix>_<file>``, or over it if
        ``prefix`` is None. Either way they go through a temporary file, so an interrupted
        correction leaves any stack already there intact, and no truncated stack.
    prefix : str or None
        Prefix of the exported file.
    export : bool
        Whether to write the frames to disk.
    return_stacks : bool
        Whether to collect and return the frames.

    Returns
    -------
    numpy.ndarray or None
        The ``(T, Y, X, C)`` float32 stack if ``return_stacks`` is True, otherwise None.
    """
    import tifffile.tifffile as tiff

    output_path = _output_path(stack_path, prefix)
    # Not ending in .tif: left behind by a killed process, no movie prefix can select it.
    write_path = output_path + ".tmp"
    writer = (
        tiff.TiffWriter(write_path, bigtiff=True, imagej=True)
        if export
        else nullcontext()
    )
    stack = None
    try:
        with writer as tif:
            for t, frame in enumerate(frames):
                if return_stacks:
                    if stack is None:
                        stack = np.empty((n_frames,) + frame.shape, dtype=np.float32)
                    stack[t] = frame
                if export:
                    tif.write(
                        np.moveaxis(frame, -1, 0).astype(np.float32, copy=False),
                        contiguous=True,
                    )
        if export:
            os.replace(write_path, output_path)
    except BaseException:
        if export and os.path.exists(write_path):
            os.remove(write_path)
        raise
    return stack


def estimate_background_per_condition(
    experiment: str,
    threshold_on_std: float = 1,
    well_option: Union[str, int, List[Union[str, int]]] = "*",
    target_channel: str = "channel_name",
    frame_range: List[int] = [0, 5],
    mode: Literal["timeseries", "tiles"] = "timeseries",
    activation_protocol: List[List[Any]] = [["gauss", 2], ["std", 4]],
    show_progress_per_pos: bool = False,
    show_progress_per_well: bool = True,
    offset: Optional[float] = None,
    fix_nan: bool = False,
    progress_callback: Optional[Callable] = None,
    movie_prefix: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Estimate the background for each condition in an experiment.

    This function calculates the background for each well within
    a given experiment by processing image frames using a specified activation
    protocol. In each frame, the pixels above the threshold in the filtered frame are
    masked; the background of a position is the median of its masked frames over time
    (``timeseries``: the frames of ``frame_range``; ``tiles``: all frames), and that of the
    well the median over its positions.

    Parameters
    ----------
    experiment : str
            The path to the experiment directory.
    threshold_on_std : float, optional
            The threshold value on the standard deviation for masking (default is 1).
    well_option : str, optional
            The option to select specific wells (default is '*').
    target_channel : str, optional
            The name of the target channel for background estimation (default is "channel_name").
    frame_range : list of int, optional
            The range of frames to consider for background estimation (default is [0, 5]).
    mode : str, optional
            The mode of background estimation, either "timeseries" or "tiles" (default is "timeseries").
    activation_protocol : list of list, optional
            The activation protocol consisting of filters and their respective parameters (default is [['gauss', 2], ['std', 4]]).
    show_progress_per_pos : bool, optional
            Whether to show progress for each position (default is False).
    show_progress_per_well : bool, optional
            Whether to show progress for each well (default is True).
    offset : float or None, optional
            A constant value to subtract from the background. Default is None.
    fix_nan : bool, optional
            Whether to interpolate NaN values in the background. Default is False.
    progress_callback : callable, optional
            A callback function to be called at each step of the process (default is None).
            If it returns False, the estimation is cancelled and None is returned.
    movie_prefix : str, optional
            The prefix of the movies to estimate the background from. Defaults to the movie
            prefix of the experiment configuration.

    Returns
    -------
    list of dict or None
            A list of dictionaries, each containing the background image (`bg`) and the
            corresponding well path (`well`), or None for a well whose background could not
            be computed. None if cancelled.

    See Also
    --------
    estimate_unreliable_edge : Estimates the unreliable edge value from the activation protocol.
    threshold_image : Thresholds an image based on the specified criteria.

    Notes
    -----
    This function assumes that the experiment directory structure and the configuration
    files follow a specific format expected by the helper functions used within.

    Examples
    --------
    >>> experiment_path = "path/to/experiment"
    >>> backgrounds = estimate_background_per_condition(experiment_path, threshold_on_std=1.5, target_channel="GFP", frame_range=[0, 10], mode="tiles")
    >>> for bg in backgrounds:
    ...     print(bg["well"], bg["bg"].shape)
    """

    if mode not in ("timeseries", "tiles"):
        raise ValueError(f"Unknown background estimation mode {mode!r}.")

    len_movie, movie_prefix, channel_index, nbr_channels = _correction_inputs(
        experiment, target_channel, movie_prefix
    )
    backgrounds = []

    for _, well_path, positions in _iter_wells(
        experiment, well_option, "*", show_progress=show_progress_per_well
    ):
        well_name, _ = extract_well_name_and_number(well_path)
        try:
            background = _estimate_well_background(
                positions,
                len_movie,
                movie_prefix,
                channel_index,
                nbr_channels,
                threshold_on_std=threshold_on_std,
                frame_range=frame_range,
                mode=mode,
                activation_protocol=activation_protocol,
                offset=offset,
                fix_nan=fix_nan,
                progress_callback=progress_callback,
                show_progress=show_progress_per_pos,
            )
        except Exception as e:
            logger.error(f"Background could not be estimated for well {well_name}: {e}")
            backgrounds.append(None)
            continue
        if background is None:
            logger.info("Background estimation cancelled by user.")
            return None
        backgrounds.append({"bg": background, "well": well_path})
        logger.info(f"Background successfully computed for well {well_name}...")

    return backgrounds


def _well_background_stacks(
    experiment: str, well_path: str, source_stacks: Dict[str, str]
) -> Dict[str, str]:
    """
    Stack of every position of a well, to estimate its background in a chain of corrections.

    The background always comes from the whole well. A position the previous step did not
    process has no stack of that step, so its movie is read instead, with a warning: if that
    step changed the channel, the two are not on the same scale.

    Parameters
    ----------
    experiment : str
        Path to the experiment.
    well_path : str
        Path to the well.
    source_stacks : dict
        The stack the previous step wrote for each position it processed.

    Returns
    -------
    dict
        The path of the stack for each position of the well that has one.
    """
    movie_prefix = _configured_movie_prefix(experiment)
    stacks = {}
    for position in get_positions_in_well(well_path):
        stack_path = _position_stack(position, None, source_stacks)
        if stack_path is None:
            stack_path = get_position_movie_path(position, prefix=movie_prefix)
            if stack_path is not None:
                logger.warning(
                    f"Position {extract_position_name(position)} was not processed by the "
                    f"previous step: its background is estimated from {os.path.basename(stack_path)}. "
                    "Select the whole well if that step changed this channel."
                )
        if stack_path is not None:
            stacks[str(position)] = stack_path
    return stacks


def _estimate_well_background(
    positions,
    len_movie: float,
    movie_prefix: Optional[str],
    channel_index: int,
    nbr_channels: int,
    threshold_on_std: float,
    frame_range: List[int],
    mode: Literal["timeseries", "tiles"],
    activation_protocol: List[List[Any]],
    offset: Optional[float] = None,
    fix_nan: bool = False,
    progress_callback: Optional[Callable] = None,
    show_progress: bool = False,
    source_stacks: Optional[Dict[str, str]] = None,
) -> Optional[np.ndarray]:
    """
    Background of a well, estimated from its positions (see `estimate_background_per_condition`).

    Returns
    -------
    numpy.ndarray or None
        The background, or None if cancelled (``progress_callback`` returned False).

    Raises
    ------
    ValueError
        If no position holds a frame to estimate the background from: the median of nothing
        is a scalar NaN, which would correct every pixel to NaN. Likewise if the threshold
        masks every pixel.
    """
    logger.info(
        f"Reconstruct a background from positions: {[extract_position_name(p) for p in positions]}..."
    )
    edge = estimate_unreliable_edge(activation_protocol)
    background_per_position = []

    for pos_path, stack_path, stack_length in _iter_movies(
        positions,
        movie_prefix,
        len_movie,
        progress_callback=progress_callback,
        show_progress=show_progress,
        stage="estimating",
        source_stacks=source_stacks,
    ):
        # Called with no progress to report, only to know whether to stop.
        if progress_callback is not None and progress_callback() is False:
            return None

        img_num_channels = _get_img_num_per_channel(
            [channel_index], int(stack_length), nbr_channels
        )[0]
        if mode == "timeseries":
            img_num_channels = img_num_channels[frame_range[0] : frame_range[1]]

        # Each frame is masked before the frames are combined: a cell seen in one
        # frame only would otherwise be blurred into the average, below the threshold.
        masked = None
        for t, img_num in enumerate(img_num_channels):
            frame = load_frames([int(img_num)], stack_path, normalize_input=False)[
                :, :, 0
            ]
            frame = _mask_non_background(
                frame, threshold_on_std, activation_protocol, edge
            )
            if masked is None:
                masked = np.empty(
                    (len(img_num_channels),) + frame.shape, dtype=np.float32
                )
            masked[t] = frame

        if masked is None:
            logger.warning(
                f"No frame of {pos_path} to estimate the background from"
                + (
                    f" in the frame range {frame_range}..."
                    if mode == "timeseries"
                    else "..."
                )
            )
        else:
            background_per_position.append(np.nanmedian(masked, axis=0))

    if not background_per_position:
        raise ValueError("no position to estimate the background from")

    background = np.nanmedian(background_per_position, axis=0).astype(float)
    # The border is never masked (the filters are unreliable there), so it says nothing.
    interior = unpad(background, edge)
    if not np.any(np.isfinite(interior)):
        raise ValueError(
            "every pixel is masked as non-background: the threshold is too low, "
            "or the frames are blank"
        )
    unknown = np.mean(np.isnan(interior))
    if unknown > 0.5:
        logger.warning(
            f"The background is unknown over {unknown:.0%} of the frame: check the threshold, "
            "or estimate it from more frames or positions..."
        )
    if progress_callback:
        progress_callback(image_preview=background)
    if offset is not None:
        background -= offset
    if fix_nan:
        background = interpolate_nan(background)
    return background


def _mask_non_background(
    frame: np.ndarray,
    threshold_on_std: float,
    activation_protocol: List[List[Any]],
    edge: Optional[int],
) -> np.ndarray:
    """
    Float copy of a frame with its non-background pixels set to NaN.

    Non-background pixels are those above ``threshold_on_std`` in the frame filtered by
    ``activation_protocol``, holes filled. An empty (all zero) frame is entirely NaN.
    """
    frame = np.array(frame, dtype=float)
    if not np.any(frame):
        frame[:] = np.nan
        return frame
    frame[
        _non_background_mask(frame.copy(), threshold_on_std, activation_protocol, edge)
    ] = np.nan
    return frame


def _non_background_mask(
    frame: np.ndarray,
    threshold_on_std: float,
    activation_protocol: List[List[Any]],
    edge: Optional[int],
    outside: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Boolean mask of the pixels above ``threshold_on_std`` in the frame filtered by
    ``activation_protocol``, holes filled.

    ``frame`` must be a float array the filters may modify in place: pass a copy to keep it.
    The pixels of ``outside`` are left out of the thresholding: a closed high-variance ring
    such as a diaphragm edge would otherwise have its whole inside masked by the hole filling.
    """
    from celldetective.filters import filter_image

    std_frame = filter_image(frame, filters=activation_protocol)
    if outside is not None:
        std_frame[outside] = np.nan
    return threshold_image(
        std_frame,
        threshold_on_std,
        np.inf,
        foreground_value=1,
        edge_exclusion=edge,
    ).astype(bool)


def correct_background_model_free(
    experiment: str,
    mode: Literal["timeseries", "tiles"] = "timeseries",
    threshold_on_std: float = 1,
    well_option: Union[str, int, List[Union[str, int]]] = "*",
    position_option: Union[str, int, List[Union[str, int]]] = "*",
    target_channel: str = "channel_name",
    frame_range: List[int] = [0, 5],
    optimize_option: bool = False,
    opt_coef_range: Union[List[float], tuple[float, float]] = [0.95, 1.05],
    opt_radius: Optional[float] = None,
    operation: Literal["divide", "subtract"] = "divide",
    clip: bool = False,
    offset: Optional[float] = None,
    show_progress_per_well: bool = True,
    show_progress_per_pos: bool = False,
    export: bool = False,
    return_stacks: bool = False,
    movie_prefix: Optional[str] = None,
    fix_nan: bool = False,
    activation_protocol: List[List[Any]] = [["gauss", 2], ["std", 4]],
    export_prefix: str = CORRECTED_PREFIX,
    progress_callback: Optional[Callable] = None,
    subset_indices: Optional[List[int]] = None,
    preview_frames: Optional[int] = None,
    source_stacks: Optional[Dict[str, str]] = None,
    **kwargs: Any,
) -> Optional[List[np.ndarray]]:
    """
    Correct the background of image stacks for a given experiment.

    This function processes image stacks by estimating and correcting the background
    for each well and position in the experiment. It supports different modes, such
    as timeseries or tiles, and offers options for optimization and exporting the results.

    Parameters
    ----------
    experiment : str
            Path to the experiment configuration.
    mode : {'timeseries', 'tiles'}, optional
            The mode of processing. Defaults to "timeseries".
    threshold_on_std : float, optional
            The threshold for the standard deviation filter to identify high-variance areas. Defaults to 1.
    well_option : str, int, or list of int, optional
            Selection of wells to process. '*' indicates all wells. Defaults to '*'.
    position_option : str, int, or list of int, optional
            Selection of positions to process within each well. '*' indicates all positions. Defaults to '*'.
    target_channel : str, optional
            The name of the target channel to be corrected. Defaults to "channel_name".
    frame_range : list of int, optional
            The range of frames to consider for background estimation. Defaults to [0, 5].
    optimize_option : bool, optional
            If True, optimize the correction coefficient. Defaults to False.
    opt_coef_range : list of float or tuple of float, optional
            The range the optimal coefficient is kept within. Defaults to [0.95, 1.05].
    opt_radius : float, optional
            Radius in pixels of the disk centred on the image over which the coefficient is
            optimized. Pixels outside (e.g. a diaphragm close to the camera black level) are
            ignored by the fit but still corrected. None (default) uses the full frame.
    operation : {'divide', 'subtract'}, optional
            The operation to apply for background correction. Defaults to 'divide'.
    clip : bool, optional
            If True, clip the corrected values to be non-negative when using subtraction. Defaults to False.
    offset : float, optional
            A constant value to subtract from the background. Defaults to None.
    show_progress_per_well : bool, optional
            If True, show progress bar for each well. Defaults to True.
    show_progress_per_pos : bool, optional
            If True, show progress bar for each position. Defaults to False.
    export : bool, optional
            If True, export the corrected stacks to files. Defaults to False.
    return_stacks : bool, optional
            If True, return the corrected stacks as a list of numpy arrays. Defaults to False.
    movie_prefix : str, optional
            The prefix of the movie files. Defaults to None.
    fix_nan : bool, optional
            Whether to interpolate NaN values in the background. Defaults to False.
    activation_protocol : list of list, optional
            The activation protocol consisting of filters and their respective parameters (default is [['gauss', 2], ['std', 4]]).
    export_prefix : str, optional
            The prefix for the exported file name. Defaults to "Corrected".
    progress_callback : callable, optional
            A callback function to be called at each step of the process (default is None).
    subset_indices : list of int, optional
            Absolute frame indices (IFDs) to correct for a preview, never exported.
    source_stacks : dict, optional
            In a chain of corrections, the stack to read for each position (see
            `first_step_outputs`). A position it does not hold is not corrected, but its movie
            still counts in the background of the well. Defaults to the movie selected by the
            prefix.
    preview_frames : int, optional
            For a preview, the number of frames to correct, spread over each movie (see
            `preview_frame_indices`). Ignored if ``subset_indices`` is given.
    **kwargs : Any
            Ignored.

    Returns
    -------
    list of numpy.ndarray, optional
            A list of corrected image stacks if `return_stacks` is True.

    Raises
    ------
    ValueError
            If the operation does not exist.
    RuntimeError
            Once the other wells are done, if the background of a well could not be estimated.

    Examples
    --------
    >>> experiment = "path/to/experiment/config"
    >>> corrected_stacks = correct_background_model_free(experiment, well_option=[0, 1], position_option='*', target_channel="DAPI", mode="timeseries", threshold_on_std=2, frame_range=[0, 10], optimize_option=True, operation='subtract', clip=True, return_stacks=True)
    >>> print(len(corrected_stacks))
    2

    """

    _check_operation(operation)
    len_movie, movie_prefix, channel_index, nbr_channels = _correction_inputs(
        experiment, target_channel, movie_prefix
    )
    stacks = []
    skipped_wells = []

    for _, well_path, positions in _iter_wells(
        experiment,
        well_option,
        position_option,
        progress_callback=progress_callback,
        show_progress=show_progress_per_well,
    ):
        well_name, _ = extract_well_name_and_number(well_path)

        # Nothing to correct, as in the empty folders of an uneven plate: not a failure.
        if not any(_position_stack(p, movie_prefix, source_stacks) for p in positions):
            logger.info(f"No movie to correct in well {well_name}... Skipping...")
            continue

        if progress_callback:
            progress_callback(status="Reconstructing background...")

        try:
            # Once per well, from all its positions, not only those to correct.
            background = _estimate_well_background(
                get_positions_in_well(well_path),
                len_movie,
                movie_prefix,
                channel_index,
                nbr_channels,
                threshold_on_std=threshold_on_std,
                frame_range=frame_range,
                mode=mode,
                activation_protocol=activation_protocol,
                offset=offset,
                fix_nan=fix_nan,
                progress_callback=progress_callback,
                show_progress=show_progress_per_pos,
                source_stacks=(
                    None
                    if source_stacks is None
                    else _well_background_stacks(experiment, well_path, source_stacks)
                ),
            )
        except Exception as e:
            logger.error(
                f'Background could not be estimated due to error "{e}"... Skipping well {well_name}...'
            )
            skipped_wells.append(f"{well_name}: {e}")
            continue
        if background is None:
            logger.info("Background correction cancelled.")
            return stacks if return_stacks else None

        if progress_callback:
            progress_callback(
                level="position", iter=-1, total=1, status="Applying background..."
            )

        for pos_path, stack_path, stack_length in _iter_movies(
            positions,
            movie_prefix,
            len_movie,
            progress_callback=progress_callback,
            show_progress=show_progress_per_pos,
            source_stacks=source_stacks,
        ):
            logger.info(
                f"Applying the correction to position {extract_position_name(pos_path)}..."
            )
            corrected_stack = apply_background_to_stack(
                stack_path,
                background,
                target_channel_index=channel_index,
                nbr_channels=nbr_channels,
                stack_length=stack_length,
                threshold_on_std=threshold_on_std,
                optimize_option=optimize_option,
                opt_coef_range=opt_coef_range,
                opt_radius=opt_radius,
                operation=operation,
                clip=clip,
                offset=offset,
                export=export,
                return_stacks=return_stacks,
                fix_nan=fix_nan,
                activation_protocol=activation_protocol,
                prefix=export_prefix,
                progress_callback=progress_callback,
                subset_indices=(
                    preview_frame_indices(stack_length, nbr_channels, preview_frames)
                    if subset_indices is None and preview_frames
                    else subset_indices
                ),
            )
            logger.info("Correction successful.")
            # Only what was written to the position: a preview leaves its data unchanged.
            if export:
                _log_preprocessing_step(
                    pos_path,
                    "model-free",
                    {
                        "target_channel": target_channel,
                        "mode": mode,
                        "operation": operation,
                        "clip": clip,
                        "threshold_on_std": threshold_on_std,
                        "offset": offset,
                        "frame_range": frame_range,
                        "optimize_option": optimize_option,
                        "opt_coef_range": opt_coef_range,
                        "opt_radius": opt_radius,
                        "fix_nan": fix_nan,
                        "activation_protocol": activation_protocol,
                        "movie_prefix": movie_prefix,
                        "export_prefix": export_prefix,
                    },
                )
            if return_stacks:
                stacks.append(corrected_stack)
            else:
                del corrected_stack
            collect()

    if skipped_wells:
        raise RuntimeError(
            "The background could not be estimated, these wells were not corrected: "
            + "; ".join(skipped_wells)
        )

    if return_stacks:
        return stacks


def preview_frame_indices(
    stack_length: float, nbr_channels: int, n_frames: int
) -> Optional[List[int]]:
    """
    Frames of a movie to correct for a preview.

    Parameters
    ----------
    stack_length : int or float
            Number of frames of the movie, possibly the configured movie length (a float)
            when the movie's own cannot be read.
    nbr_channels : int
            Number of channels, interleaved in the movie.
    n_frames : int
            Number of frames wanted.

    Returns
    -------
    list of int or None
            The absolute frame indices (IFDs) of up to ``n_frames`` frames spread over the
            movie, first and last included, or None (the whole movie) for a movie without
            frames.
    """
    stack_length = int(stack_length)
    if stack_length < 1:
        return None
    frames = np.unique(
        np.linspace(0, stack_length - 1, min(n_frames, stack_length)).round()
    )
    return [int(t) * nbr_channels for t in frames]


def _best_l1_coefficient(target: np.ndarray, background: np.ndarray) -> float:
    """
    Coefficient ``c`` minimizing ``sum(|target - c * background|)``, exactly.

    As ``|t - c * b| = |b| * |t / b - c|``, the loss is minimized by the median of the ratios
    ``target / background`` weighted by ``|background|``. Pixels where the background is 0
    add a constant to the loss and are left out.

    Rather than sorting all the ratios, they are binned and only the bin holding the median
    is kept, until few enough are left to sort: a few linear passes over the frame.

    Parameters
    ----------
    target : numpy.ndarray
        Finite background pixels of the frame, 1D.
    background : numpy.ndarray
        Finite background model values at the same pixels, 1D.

    Returns
    -------
    float
        The optimal coefficient, the smallest one on a tie; 1 if the background is 0 at
        every pixel.
    """

    nonzero = background != 0
    if not np.any(nonzero):
        return 1.0
    ratio = target[nonzero] / background[nonzero]
    weight = np.abs(background[nonzero])
    half = 0.5 * weight.sum()
    below = 0.0  # weight of the ratios left out below the kept ones

    bins = 4096
    while ratio.size > bins:
        low, high = ratio.min(), ratio.max()
        scale = (bins - 1) / (high - low) if high > low else np.inf
        if not np.isfinite(scale):
            break
        # The bin index grows with the ratio: the bins before the median one hold the
        # ratios below all of those kept.
        index = np.minimum(((ratio - low) * scale).astype(np.intp), bins - 1)
        cumulative = np.cumsum(np.bincount(index, weights=weight, minlength=bins))
        median_bin = min(np.searchsorted(cumulative, half - below), bins - 1)
        if median_bin > 0:
            below += cumulative[median_bin - 1]
        kept = index == median_bin
        ratio, weight = ratio[kept], weight[kept]

    order = np.argsort(ratio)
    cumulative = below + np.cumsum(weight[order])
    median = min(np.searchsorted(cumulative, half), ratio.size - 1)
    return float(ratio[order[median]])


def apply_background_to_stack(
    stack_path: str,
    background: np.ndarray,
    target_channel_index: int = 0,
    nbr_channels: int = 1,
    stack_length: Optional[int] = 45,
    offset: Optional[float] = None,
    activation_protocol: List[List[Any]] = [["gauss", 2], ["std", 4]],
    threshold_on_std: float = 1,
    optimize_option: bool = True,
    opt_coef_range: Union[List[float], tuple[float, float]] = (0.95, 1.05),
    opt_radius: Optional[float] = None,
    operation: Literal["divide", "subtract"] = "divide",
    clip: bool = False,
    export: bool = False,
    prefix: Optional[str] = CORRECTED_PREFIX,
    fix_nan: bool = False,
    return_stacks: bool = True,
    progress_callback: Optional[Callable] = None,
    subset_indices: Optional[List[int]] = None,
) -> Optional[np.ndarray]:
    """
    Apply background correction to an image stack.

    This function corrects the background of an image stack by applying a specified operation
    (either division or subtraction) between the image stack and the background. The
    background can be scaled in each frame by the coefficient that best fits it to the
    background pixels of the frame (least absolute deviations).

    Parameters
    ----------
    stack_path : str
            The path to the image stack file.
    background : numpy.ndarray
            The background image to be applied for correction.
    target_channel_index : int, optional
            The index of the target channel to be corrected. Defaults to 0.
    nbr_channels : int, optional
            The number of channels in the image stack. Defaults to 1.
    stack_length : int, optional
            The length of the image stack (number of frames). If None, the length is auto-detected. Defaults to 45.
    offset : float or None, optional
            A constant value to subtract from the image. Default is None.
    activation_protocol : list of list, optional
            The activation protocol consisting of filters and their respective parameters (default is [['gauss', 2], ['std', 4]]).
    threshold_on_std : float, optional
            The threshold for the standard deviation filter to identify high-variance areas. Defaults to 1.
    optimize_option : bool, optional
            If True, scale the background by the optimal coefficient in each frame. Defaults to True.
    opt_coef_range : list of float or tuple of float, optional
            The range the optimal coefficient is kept within: a coefficient out of it is set
            to the closest bound, with a warning. Defaults to (0.95, 1.05).
    opt_radius : float, optional
            Radius in pixels of the disk centred on the image over which the coefficient is
            optimized. None (default) uses the full frame.
    operation : {'divide', 'subtract'}, optional
            The operation to apply for background correction. Defaults to 'divide'.
    clip : bool, optional
            If True, clip the corrected values to be non-negative when using subtraction. Defaults to False.
    export : bool, optional
            If True, export the corrected stack to a file. Defaults to False.
    prefix : str or None, optional
            The prefix for the exported file name. None overwrites the stack, through a
            temporary file. Defaults to "Corrected".
    fix_nan : bool, optional
            Whether to interpolate NaN values: those of the background once before it is
            applied, then those of a corrected frame only if some are left. Default is False.
    return_stacks : bool, optional
            Whether to return the corrected stack. Defaults to True.
    progress_callback : callable, optional
            A callback function to be called at each step of the process (default is None).
    subset_indices : list of int, optional
            Absolute frame indices (IFDs) to correct instead of the whole stack, for a
            preview. Ignored when exporting.

    Returns
    -------
    corrected_stack : numpy.ndarray, optional
            The (T, Y, X, C) float32 background-corrected stack if `return_stacks` is True.

    Examples
    --------
    >>> stack_path = "path/to/stack.tif"
    >>> background = np.zeros((512, 512))  # Example background
    >>> corrected_stack = apply_background_to_stack(stack_path, background, target_channel_index=0, nbr_channels=3, stack_length=45, optimize_option=False, operation='subtract', clip=True)
    >>> print(corrected_stack.shape)
    (45, 512, 512, 3)

    """

    if stack_length is None:
        stack_length = auto_load_number_of_frames(stack_path, nbr_channels)
        if stack_length is None:
            logger.error("stack length not provided")
            return None

    _check_operation(operation)

    background = np.asarray(background, dtype=float)
    if fix_nan:
        background = interpolate_nan(background)
    bg_valid = np.isfinite(background)

    if optimize_option:
        from celldetective.utils.registration import radial_distance

        coef_min, coef_max = sorted(opt_coef_range)
        edge = estimate_unreliable_edge(activation_protocol)
        bg_crop = unpad(background, edge)
        fit_region = bg_valid
        outside = None
        if opt_radius is not None:
            outside = radial_distance(background.shape) > opt_radius
            fit_region = fit_region & ~outside
        fit_region_crop = unpad(fit_region, edge)

    # A subset of frames is only corrected for a preview, never exported.
    if subset_indices is None or export:
        frame_indices = range(0, int(stack_length * nbr_channels), nbr_channels)
    else:
        frame_indices = subset_indices

    def coefficient(i, target_img):
        # A copy: target_img is the frame corrected next. The radius is left out of the
        # thresholding too.
        mask = _non_background_mask(
            target_img.copy(), threshold_on_std, activation_protocol, edge, outside
        )

        target_crop = unpad(target_img, edge)
        valid = fit_region_crop & ~unpad(mask, edge) & np.isfinite(target_crop)

        if not np.any(valid):
            logger.warning(
                f"IFD {i}; no background pixel left to optimize the coefficient, "
                "check the fit radius and threshold... Using 1."
            )
            return 1
        c = _best_l1_coefficient(target_crop[valid], bg_crop[valid])
        if not coef_min <= c <= coef_max:
            # The loss is convex: the closest bound is the best coefficient of the range.
            logger.warning(
                f"IFD {i}; optimal coefficient {c:.4f} out of the range "
                f"[{coef_min}, {coef_max}], set to the closest bound..."
            )
            return min(max(c, coef_min), coef_max)
        logger.info(f"IFD {i}; optimal coefficient: {c:.4f}...")
        return c

    apply = np.divide if operation == "divide" else np.subtract

    def corrected_frames():
        for i in frame_indices:
            frames = load_frames(
                list(np.arange(i, (i + nbr_channels))), stack_path, normalize_input=False
            ).astype(float)
            target_img = frames[:, :, target_channel_index].copy()
            if offset is not None:
                target_img -= offset

            c = coefficient(i, target_img) if optimize_option else 1
            scaled = background if c == 1 else background * c

            # NaN where the background is unknown; a NaN of the frame carries through.
            correction = np.full(target_img.shape, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                apply(target_img, scaled, out=correction, where=bg_valid)
            if operation == "subtract" and clip:
                correction[correction <= 0.0] = 0.0

            invalid = ~np.isfinite(correction)
            if np.any(invalid):
                correction[invalid] = np.nan
                # The background is already interpolated: only a frame left with NaNs
                # (e.g. 0 / 0 where the background is 0) still needs it, and it is costly.
                if fix_nan:
                    correction = interpolate_nan(correction)
            frames[:, :, target_channel_index] = correction
            yield frames

            if progress_callback:
                progress_callback(
                    level="frame",
                    iter=i,
                    total=int(stack_length * nbr_channels),
                    stage="correcting",
                )

    return _write_frames(
        corrected_frames(),
        len(frame_indices),
        stack_path,
        prefix,
        export,
        return_stacks,
    )


def paraboloid(
    x: Union[float, np.ndarray],
    y: Union[float, np.ndarray],
    a: float,
    b: float,
    c: float,
    d: float,
    e: float,
    g: float,
) -> Union[float, np.ndarray]:
    """
    Compute the value of a 2D paraboloid function.

    This function evaluates a paraboloid defined by the equation:
    `a * x ** 2 + b * y ** 2 + c * x * y + d * x + e * y + g`.

    Parameters
    ----------
    x : float or numpy.ndarray
            The x-coordinate(s) at which to evaluate the paraboloid.
    y : float or numpy.ndarray
            The y-coordinate(s) at which to evaluate the paraboloid.
    a : float
            The coefficient of the x^2 term.
    b : float
            The coefficient of the y^2 term.
    c : float
            The coefficient of the x*y term.
    d : float
            The coefficient of the x term.
    e : float
            The coefficient of the y term.
    g : float
            The constant term.

    Returns
    -------
    float or numpy.ndarray
            The value of the paraboloid at the given (x, y) coordinates. If `x` and
            `y` are arrays, the result is an array of the same shape.

    Examples
    --------
    >>> paraboloid(1, 2, 1, 1, 0, 0, 0, 0)
    5
    >>> paraboloid(np.array([1, 2]), np.array([3, 4]), 1, 1, 0, 0, 0, 0)
    array([10, 20])

    Notes
    -----
    The paraboloid function is a quadratic function in two variables, commonly used
    to model surfaces in three-dimensional space.
    """

    return a * x**2 + b * y**2 + c * x * y + d * x + e * y + g


def plane(
    x: Union[float, np.ndarray],
    y: Union[float, np.ndarray],
    a: float,
    b: float,
    c: float,
) -> Union[float, np.ndarray]:
    """
    Compute the value of a plane function.

    This function evaluates a plane defined by the equation:
    `a * x + b * y + c`.

    Parameters
    ----------
    x : float or numpy.ndarray
            The x-coordinate(s) at which to evaluate the plane.
    y : float or numpy.ndarray
            The y-coordinate(s) at which to evaluate the plane.
    a : float
            The coefficient of the x term.
    b : float
            The coefficient of the y term.
    c : float
            The constant term.

    Returns
    -------
    float or numpy.ndarray
            The value of the plane at the given (x, y) coordinates. If `x` and
            `y` are arrays, the result is an array of the same shape.

    Examples
    --------
    >>> plane(1, 2, 3, 4, 5)
    16
    >>> plane(np.array([1, 2]), np.array([3, 4]), 3, 4, 5)
    array([20, 27])

    Notes
    -----
    The plane function is a linear function in two variables, commonly used
    to model flat surfaces in three-dimensional space.
    """

    return a * x + b * y + c


def _fit_surface(
    image: np.ndarray,
    surface: Callable,
    initial_values: Dict[str, float],
    cell_masks: Optional[np.ndarray],
    edge_exclusion: Optional[int],
    downsample: int,
) -> np.ndarray:
    """
    Fit ``surface`` to the image by least squares, over the pixels that are not masked.

    The unknown (NaN) pixels, as a previous correction can leave, are left out of the fit too.

    Raises
    ------
    ValueError
        If too few pixels are left to fit the surface. Weighted to nothing, the fit would
        otherwise return its starting values as if it had worked.
    """
    from lmfit import Parameters, Model

    yy, xx = np.ogrid[: image.shape[0], : image.shape[1]]
    masks = np.zeros(1) if cell_masks is None else cell_masks

    # Downsample for faster fitting
    step = max(int(downsample), 1)
    image_fit, xx_fit, yy_fit, masks_fit = (
        (a if edge_exclusion is None else unpad(a, edge_exclusion))[::step, ::step]
        for a in (np.broadcast_to(a, image.shape) for a in (image, xx, yy, masks))
    )
    known = np.isfinite(image_fit)
    weights_fit = np.where((masks_fit > 0) | ~known, 0.0, 1.0)
    # Even without weight, a NaN stops the fit.
    image_fit = np.where(known, image_fit, 0.0)

    if np.count_nonzero(weights_fit) < len(initial_values):
        raise UnfittableBackgroundError(
            "Too few background pixels are left to fit the background: "
            "the threshold is too low, or the field too dense."
        )

    params = Parameters()
    for name, value in initial_values.items():
        params.add(name, value=value)
    model = Model(surface, independent_vars=["x", "y"])
    result = model.fit(
        image_fit, x=xx_fit, y=yy_fit, weights=weights_fit, params=params, max_nfev=3000
    )
    return surface(xx, yy, **result.params)


def fit_plane(
    image: np.ndarray,
    cell_masks: Optional[np.ndarray] = None,
    edge_exclusion: Optional[int] = None,
    downsample: int = 1,
) -> np.ndarray:
    """
    Fit a plane to the given image data.

    This function fits a plane to the provided image data using least squares
    regression. It constructs a mesh grid based on the dimensions of the image
    and fits a plane model to the data points. If cell masks are provided,
    areas covered by cell masks will be excluded from the fitting process.

    Parameters
    ----------
    image : numpy.ndarray
            The input image data.
    cell_masks : numpy.ndarray, optional
            An array specifying cell masks. If provided, areas covered by cell masks
            will be excluded from the fitting process (default is None).
    edge_exclusion : int, optional
            The size of the edge to exclude from the fitting process (default is None).
    downsample : int, optional
            The downsampling factor to reduce the number of points used for fitting.
            Default is 1, all the points.

    Returns
    -------
    numpy.ndarray
            The fitted plane.

    Notes
    -----
    - The `cell_masks` parameter allows excluding areas covered by cell masks from
      the fitting process.
    - The `edge_exclusion` parameter allows excluding edges of the specified size
      from the fitting process to avoid boundary effects.

    See Also
    --------
    plane : The plane function used for fitting.
    """

    return _fit_surface(
        image, plane, dict(a=1, b=1, c=1), cell_masks, edge_exclusion, downsample
    )


def fit_paraboloid(
    image: np.ndarray,
    cell_masks: Optional[np.ndarray] = None,
    edge_exclusion: Optional[int] = None,
    downsample: int = 10,
) -> np.ndarray:
    """
    Fit a paraboloid to the given image data.

    This function fits a paraboloid to the provided image data using least squares
    regression. It constructs a mesh grid based on the dimensions of the image
    and fits a paraboloid model to the data points. If cell masks are provided,
    areas covered by cell masks will be excluded from the fitting process.

    Parameters
    ----------
    image : numpy.ndarray
            The input image data.
    cell_masks : numpy.ndarray, optional
            An array specifying cell masks. If provided, areas covered by cell masks
            will be excluded from the fitting process (default is None).
    edge_exclusion : int, optional
            The size of the edge to exclude from the fitting process (default is None).
    downsample : int, optional
            The downsampling factor to reduce the number of points used for fitting.
            Default is 10.

    Returns
    -------
    numpy.ndarray
            The fitted paraboloid.

    Notes
    -----
    - The `cell_masks` parameter allows excluding areas covered by cell masks from
      the fitting process.
    - The `edge_exclusion` parameter allows excluding edges of the specified size
      from the fitting process to avoid boundary effects.
    - Downsampling significantly speeds up the fitting process for large images
      without compromising the accuracy of the low-frequency background estimate.

    See Also
    --------
    paraboloid : The paraboloid function used for fitting.
    """

    return _fit_surface(
        image,
        paraboloid,
        dict(a=1.0e-05, b=1.0e-05, c=1.0e-06, d=0.01, e=0.01, g=100),
        cell_masks,
        edge_exclusion,
        downsample,
    )


def correct_background_model(
    experiment: str,
    well_option: Union[str, int, List[Union[str, int]]] = "*",
    position_option: Union[str, int, List[Union[str, int]]] = "*",
    target_channel: str = "channel_name",
    threshold_on_std: float = 1,
    model: Literal["paraboloid", "plane"] = "paraboloid",
    operation: Literal["divide", "subtract"] = "divide",
    clip: bool = False,
    show_progress_per_well: bool = True,
    show_progress_per_pos: bool = False,
    export: bool = False,
    return_stacks: bool = False,
    movie_prefix: Optional[str] = None,
    activation_protocol: List[List[Any]] = [["gauss", 2], ["std", 4]],
    export_prefix: str = CORRECTED_PREFIX,
    progress_callback: Optional[Callable] = None,
    downsample: int = 10,
    subset_indices: Optional[List[int]] = None,
    source_stacks: Optional[Dict[str, str]] = None,
    offset: Optional[float] = None,
    **kwargs: Any,
) -> Optional[List[np.ndarray]]:
    """
    Correct background in image stacks using a specified model.

    This function corrects the background in image stacks obtained from an experiment
    using a specified background correction model. It supports various options for
    specifying wells, positions, target channel, and background correction parameters.

    Parameters
    ----------
    experiment : str
            The path to the experiment directory.
    well_option : str, int, or list of int, optional
            The option to select specific wells. '*' indicates all wells. Defaults to '*'.
    position_option : str, int, or list of int, optional
            The option to select specific positions. '*' indicates all positions. Defaults to '*'.
    target_channel : str, optional
            The name of the target channel for background correction (default is "channel_name").
    threshold_on_std : float, optional
            The threshold value on the standard deviation for masking (default is 1).
    model : {'paraboloid', 'plane'}, optional
            The background correction model to use, either 'paraboloid' or 'plane' (default is 'paraboloid').
    operation : {'divide', 'subtract'}, optional
            The operation to apply for background correction, either 'divide' or 'subtract' (default is 'divide').
    clip : bool, optional
            Whether to clip the corrected image to ensure non-negative values (default is False).
    show_progress_per_well : bool, optional
            Whether to show progress for each well (default is True).
    show_progress_per_pos : bool, optional
            Whether to show progress for each position (default is False).
    export : bool, optional
            Whether to export the corrected stacks (default is False).
    return_stacks : bool, optional
            Whether to return the corrected stacks (default is False).
    movie_prefix : str, optional
            The prefix for the movie files (default is None).
    activation_protocol : list of list, optional
            The activation protocol consisting of filters and their respective parameters (default is [['gauss',2],['std',4]]).
    export_prefix : str, optional
            The prefix for exported corrected stacks (default is 'Corrected').
    progress_callback : callable, optional
            A callback function to be called at each step of the process (default is None).
    downsample : int, optional
            The downsampling factor to reduce the number of points used for fitting (default is 10).
    subset_indices : list of int, optional
            Absolute frame indices (IFDs) to correct for a preview, never exported.
    source_stacks : dict, optional
            In a chain of corrections, the stack to read for each position (see
            `first_step_outputs`). A position it does not hold is skipped. Defaults to the movie
            selected by the prefix.
    offset : float, optional
            Camera black level, taken off both the image and the fitted background, as in the
            model-free correction: a division gives (image - offset) / (background - offset). A
            subtraction is unchanged. Defaults to None, no offset.
    **kwargs : Any
            Ignored.

    Returns
    -------
    list of numpy.ndarray, optional
            A list of corrected image stacks if `return_stacks` is True, otherwise None.

    Notes
    -----
    - This function assumes that the experiment directory structure and the configuration
      files follow a specific format expected by the helper functions used within.
    - Supported background correction models are 'paraboloid' and 'plane'.
    - Supported background correction operations are 'divide' and 'subtract'.

    See Also
    --------
    fit_and_apply_model_background_to_stack : Function to fit and apply background correction to an image stack.
    """

    _check_operation(operation)
    len_movie, movie_prefix, channel_index, nbr_channels = _correction_inputs(
        experiment, target_channel, movie_prefix
    )
    stacks = []

    for _, _, positions in _iter_wells(
        experiment,
        well_option,
        position_option,
        progress_callback=progress_callback,
        show_progress=show_progress_per_well,
    ):
        for pos_path, stack_path, stack_length in _iter_movies(
            positions,
            movie_prefix,
            len_movie,
            progress_callback=progress_callback,
            show_progress=show_progress_per_pos,
            source_stacks=source_stacks,
        ):
            logger.info(
                f"Applying the correction to position {extract_position_name(pos_path)}..."
            )
            corrected_stack = fit_and_apply_model_background_to_stack(
                stack_path,
                target_channel_index=channel_index,
                model=model,
                nbr_channels=nbr_channels,
                stack_length=stack_length,
                threshold_on_std=threshold_on_std,
                operation=operation,
                clip=clip,
                export=export,
                activation_protocol=activation_protocol,
                prefix=export_prefix,
                return_stacks=return_stacks,
                progress_callback=progress_callback,
                downsample=downsample,
                subset_indices=subset_indices,
                offset=offset,
            )
            logger.info("Correction successful.")
            # Only what was written to the position: a preview leaves its data unchanged.
            if export:
                _log_preprocessing_step(
                    pos_path,
                    "model",
                    {
                        "target_channel": target_channel,
                        "model": model,
                        "operation": operation,
                        "clip": clip,
                        "offset": offset,
                        "threshold_on_std": threshold_on_std,
                        "activation_protocol": activation_protocol,
                        "downsample": downsample,
                        "movie_prefix": movie_prefix,
                        "export_prefix": export_prefix,
                    },
                )
            if return_stacks:
                stacks.append(corrected_stack)
            else:
                del corrected_stack
            collect()

    if return_stacks:
        return stacks


def fit_and_apply_model_background_to_stack(
    stack_path: str,
    target_channel_index: int = 0,
    nbr_channels: int = 1,
    stack_length: Optional[int] = 45,
    threshold_on_std: float = 1,
    operation: Literal["divide", "subtract"] = "divide",
    model: Literal["paraboloid", "plane"] = "paraboloid",
    clip: bool = False,
    export: bool = False,
    activation_protocol: List[List[Any]] = [["gauss", 2], ["std", 4]],
    prefix: str = CORRECTED_PREFIX,
    return_stacks: bool = True,
    progress_callback: Optional[Callable] = None,
    downsample: int = 10,
    subset_indices: Optional[List[int]] = None,
    offset: Optional[float] = None,
) -> Optional[np.ndarray]:
    """
    Fit and apply a background correction model to an image stack.

    This function fits a background correction model to each frame of the image stack
    and applies the correction accordingly. It supports various options for specifying
    the target channel, number of channels, stack length, threshold on standard deviation,
    correction operation, correction model, clipping, and export.

    Parameters
    ----------
    stack_path : str
            The path to the image stack.
    target_channel_index : int, optional
            The index of the target channel for background correction (default is 0).
    nbr_channels : int, optional
            The number of channels in the image stack (default is 1).
    stack_length : int, optional
            The length of the stack (default is 45).
    threshold_on_std : float, optional
            The threshold value on the standard deviation for masking (default is 1).
    operation : {'divide', 'subtract'}, optional
            The operation to apply for background correction, either 'divide' or 'subtract' (default is 'divide').
    model : {'paraboloid', 'plane'}, optional
            The background correction model to use, either 'paraboloid' or 'plane' (default is 'paraboloid').
    clip : bool, optional
            Whether to clip the corrected image to ensure non-negative values (default is False).
    export : bool, optional
            Whether to export the corrected image stack (default is False).
    offset : float, optional
            Camera black level, taken off both the image and the fitted background, as in the
            model-free correction: a division gives (image - offset) / (background - offset). A
            subtraction is unchanged. Defaults to None, no offset.
    activation_protocol : list of list, optional
            The activation protocol consisting of filters and their respective parameters (default is [['gauss',2],['std',4]]).
    prefix : str, optional
            The prefix for exported corrected stacks (default is 'Corrected').
    return_stacks : bool, optional
            Whether to return the corrected stacks (default is True).
    progress_callback : callable, optional
            A callback function to be called at each step of the process (default is None).
    downsample : int, optional
            The downsampling factor to reduce the number of points used for fitting (default is 10).
    subset_indices : list of int, optional
            List of absolute frame indices to process (default is None).

    Returns
    -------
    numpy.ndarray, optional
            The corrected image stack if `return_stacks` is True, otherwise None.

    Raises
    ------
    ValueError
            If the corrected channel is NaN in every frame, as with an offset above the
            background, or if a frame cannot be corrected. No stack is written.

    Notes
    -----
    - The function loads frames from the image stack, applies background correction to each frame,
      and stores the corrected frames in a new stack.
    - Supported background correction models are 'paraboloid' and 'plane'.
    - Supported background correction operations are 'divide' and 'subtract'.

    See Also
    --------
    field_correction : Function to apply background correction to an image.
    """

    from tqdm import tqdm

    stack_length_auto = auto_load_number_of_frames(stack_path, nbr_channels)
    if stack_length_auto is None and stack_length is None:
        logger.error("Stack length not provided...")
        return None
    if stack_length_auto is not None:
        stack_length = stack_length_auto

    # A subset of frames is only corrected for a preview, never exported.
    if subset_indices is None or export:
        frame_indices = range(0, int(stack_length * nbr_channels), nbr_channels)
    else:
        frame_indices = subset_indices

    def corrected_frames():
        any_value = False
        for i in tqdm(frame_indices):
            frames = load_frames(
                list(np.arange(i, (i + nbr_channels))),
                stack_path,
                normalize_input=False,
            ).astype(float)
            frames[:, :, target_channel_index] = field_correction(
                frames[:, :, target_channel_index].copy(),
                threshold=threshold_on_std,
                operation=operation,
                model=model,
                clip=clip,
                activation_protocol=activation_protocol,
                downsample=downsample,
                offset=offset,
            )
            any_value |= bool(np.any(np.isfinite(frames[:, :, target_channel_index])))
            yield frames

            if progress_callback:
                progress_callback(
                    level="frame",
                    iter=int(i // nbr_channels),
                    total=stack_length,
                    stage="correcting",
                )
        # A dark frame can be all NaN, but not the whole movie. Before the stack is replaced.
        if not any_value:
            raise ValueError(
                "The corrected channel is NaN in every frame: the fitted background is never "
                "positive. Check that the offset is below the background."
            )

    return _write_frames(
        corrected_frames(),
        len(frame_indices),
        stack_path,
        prefix,
        export,
        return_stacks,
    )


def field_correction(
    img: np.ndarray,
    threshold: float = 1,
    operation: Literal["divide", "subtract"] = "divide",
    model: Literal["paraboloid", "plane"] = "paraboloid",
    clip: bool = False,
    return_bg: bool = False,
    activation_protocol: List[List[Any]] = [["gauss", 2], ["std", 4]],
    downsample: int = 10,
    offset: Optional[float] = None,
) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """
    Apply field correction to an image.

    This function applies field correction to the given image based on the specified parameters
    including the threshold on standard deviation, operation, background correction model, clipping,
    and activation protocol.

    Parameters
    ----------
    img : numpy.ndarray
            The input image to be corrected.
    threshold : float, optional
            The threshold value on the image, post activation protocol for masking out cells (default is 1).
    operation : {'divide', 'subtract'}, optional
            The operation to apply for background correction, either 'divide' or 'subtract' (default is 'divide').
    model : {'paraboloid', 'plane'}, optional
            The background correction model to use, either 'paraboloid' or 'plane' (default is 'paraboloid').
    clip : bool, optional
            Whether to clip the corrected image to ensure non-negative values (default is False).
    return_bg : bool, optional
            Whether to return the background along with the corrected image (default is False).
    activation_protocol : list of list, optional
            The activation protocol consisting of filters and their respective parameters (default is [['gauss',2],['std',4]]).
    downsample : int, optional
            The downsampling factor to reduce the number of points used for fitting (default is 10).
    offset : float, optional
            Camera black level, taken off both the image and the fitted background, as in the
            model-free correction: a division gives (image - offset) / (background - offset). A
            subtraction is unchanged. Defaults to None, no offset.

    Returns
    -------
    numpy.ndarray or tuple of (numpy.ndarray, numpy.ndarray)
            The corrected image or a tuple containing the corrected image and the background, depending on the value of `return_bg`.

    Notes
    -----
    - This function first estimates the unreliable edge based on the activation protocol.
    - It then applies thresholding to obtain a mask for the background.
    - Next, it fits a background model to the image using the specified model.
    - Depending on the operation specified, it either divides or subtracts the background from the image.
    - If `clip` is True and operation is 'subtract', negative values in the corrected image are clipped to 0.
    - A division is NaN where the fitted background is not positive: the ratio means nothing there.
    - A ValueError is raised if the operation does not exist or too few background pixels are left to fit.
    - If `return_bg` is True, the function returns a tuple containing the corrected image and the background as applied, offset taken off.

    See Also
    --------
    fit_background_model : Function to fit a background model to an image.
    threshold_image : Function to apply thresholding to an image.
    """

    _check_operation(operation)
    # A float copy: below the black level, an unsigned image would wrap around.
    img = np.array(img, dtype=float)
    if np.percentile(img, 99.9) == 0.0:
        # A blank frame: nothing was fitted.
        if return_bg:
            return img, np.full(img.shape, np.nan)
        return img

    edge = estimate_unreliable_edge(activation_protocol)
    mask = _non_background_mask(img.copy(), threshold, activation_protocol, edge)
    masked_fraction = np.mean(unpad(mask, edge))
    if masked_fraction > 0.75:
        # On simulated cells the fit held up to 66% of the pixels masked, and failed at 89%.
        logger.warning(
            f"{masked_fraction:.0%} of the frame is masked as non-background: the fitted "
            "background may be unreliable. Check the threshold, or consider a model-free correction."
        )
    background = fit_background_model(
        img, cell_masks=mask, model=model, edge_exclusion=edge, downsample=downsample
    )
    if offset:
        background = background - offset
        img = img - offset

    if operation == "divide":
        positive = background > 0
        if not np.all(positive):
            logger.warning(
                f"The fitted background is not positive over {np.mean(~positive):.1%} of "
                "the frame: the division is NaN there..."
            )
        correction = np.full(img.shape, np.nan)
        np.divide(img, background, out=correction, where=positive)
    else:
        correction = np.subtract(img, background)
        if clip:
            correction[correction <= 0.0] = 0.0

    if return_bg:
        return correction, background
    return correction


def fit_background_model(
    img: np.ndarray,
    cell_masks: Optional[np.ndarray] = None,
    model: Literal["paraboloid", "plane"] = "paraboloid",
    edge_exclusion: Optional[int] = None,
    downsample: int = 10,
) -> Optional[np.ndarray]:
    """
    Fit a background model to the given image.

    This function fits a background model to the given image using either a paraboloid or plane model.
    It supports optional cell masks and edge exclusion for fitting.

    Parameters
    ----------
    img : numpy.ndarray
            The input image data.
    cell_masks : numpy.ndarray, optional
            An array specifying cell masks. If provided, areas covered by cell masks will be excluded from the fitting process.
    model : {'paraboloid', 'plane'}, optional
            The background model to fit, either 'paraboloid' or 'plane' (default is 'paraboloid').
    edge_exclusion : int or None, optional
            The size of the border to exclude from fitting (default is None).
    downsample : int, optional
            The downsampling factor to reduce the number of points used for fitting (default is 10).

    Returns
    -------
    numpy.ndarray
            The fitted background model.

    Raises
    ------
    ValueError
            If the model does not exist, or too few pixels are left to fit it.

    Notes
    -----
    - This function fits a background model to the image using either a paraboloid or plane model based on the specified `model`.
    - If `cell_masks` are provided, areas covered by cell masks will be excluded from the fitting process.
    - If `edge_exclusion` is provided, a border of the specified size will be excluded from fitting.

    See Also
    --------
    fit_paraboloid : Function to fit a paraboloid model to an image.
    fit_plane : Function to fit a plane model to an image.
    """

    fits = {"paraboloid": fit_paraboloid, "plane": fit_plane}
    if model not in fits:
        raise ValueError(f"Unknown model {model!r}: it must be one of {sorted(fits)}.")
    return fits[model](
        img.astype(float),
        cell_masks=cell_masks,
        edge_exclusion=edge_exclusion,
        downsample=downsample,
    )


def correct_channel_offset(
    experiment: str,
    well_option: Union[str, int, List[Union[str, int]]] = "*",
    position_option: Union[str, int, List[Union[str, int]]] = "*",
    target_channel: str = "channel_name",
    correction_horizontal: int = 0,
    correction_vertical: int = 0,
    show_progress_per_well: bool = True,
    show_progress_per_pos: bool = True,
    export: bool = False,
    return_stacks: bool = False,
    movie_prefix: Optional[str] = None,
    export_prefix: str = CORRECTED_PREFIX,
    progress_callback: Optional[Callable] = None,
    source_stacks: Optional[Dict[str, str]] = None,
    **kwargs: Any,
) -> Optional[List[np.ndarray]]:
    """
    Correct the channel shift (chromatic aberration) for an entire experiment.

    This function iterates through all selected wells and positions, correcting the channel offset
    for each specified target channel.

    Parameters
    ----------
    experiment : str
            The path to the experiment directory.
    well_option : str, int, or list of int, optional
            The option to select specific wells. '*' indicates all wells. Defaults to '*'.
    position_option : str, int, or list of int, optional
            The option to select specific positions. '*' indicates all positions. Defaults to '*'.
    target_channel : str, optional
            The name of the target channel for correction (default is "channel_name").
    correction_horizontal : int, optional
            The horizontal shift to apply (default is 0).
    correction_vertical : int, optional
            The vertical shift to apply (default is 0).
    show_progress_per_well : bool, optional
            Whether to show progress for each well (default is True).
    show_progress_per_pos : bool, optional
            Whether to show progress for each position (default is True).
    export : bool, optional
            Whether to export the corrected stacks (default is False).
    return_stacks : bool, optional
            Whether to return the corrected stacks (default is False).
    movie_prefix : str, optional
            The prefix for the movie files (default is None).
    export_prefix : str, optional
            The prefix for exported corrected stacks (default is 'Corrected').
    progress_callback : callable, optional
            A callback function to be called at each step of the process (default is None).
    source_stacks : dict, optional
            In a chain of corrections, the stack to read for each position (see
            `first_step_outputs`). A position it does not hold is skipped. Defaults to the movie
            selected by the prefix.
    **kwargs : Any
            Additional keyword arguments.

    Returns
    -------
    list of numpy.ndarray or None
            A list of corrected stacks if `return_stacks` is True, otherwise None.
    """

    len_movie, movie_prefix, channel_index, nbr_channels = _correction_inputs(
        experiment, target_channel, movie_prefix
    )
    stacks = []

    for _, _, positions in _iter_wells(
        experiment,
        well_option,
        position_option,
        progress_callback=progress_callback,
        show_progress=show_progress_per_well,
    ):
        for pos_path, stack_path, stack_length in _iter_movies(
            positions,
            movie_prefix,
            len_movie,
            progress_callback=progress_callback,
            show_progress=show_progress_per_pos,
            source_stacks=source_stacks,
        ):
            logger.info(
                f"Applying the correction to position {extract_position_name(pos_path)}..."
            )
            corrected_stack = correct_channel_offset_single_stack(
                stack_path,
                target_channel_index=channel_index,
                nbr_channels=nbr_channels,
                stack_length=stack_length,
                correction_vertical=correction_vertical,
                correction_horizontal=correction_horizontal,
                export=export,
                prefix=export_prefix,
                return_stacks=return_stacks,
                progress_callback=progress_callback,
            )

            logger.info("Correction successful.")
            # Only what was written to the position: a preview leaves its data unchanged.
            if export:
                _log_preprocessing_step(
                    pos_path,
                    "offset",
                    {
                        "target_channel": target_channel,
                        "correction_horizontal": correction_horizontal,
                        "correction_vertical": correction_vertical,
                        "movie_prefix": movie_prefix,
                        "export_prefix": export_prefix,
                    },
                )
            if return_stacks:
                stacks.append(corrected_stack)
            else:
                del corrected_stack
            collect()

    if return_stacks:
        return stacks


def correct_channel_offset_single_stack(
    stack_path: str,
    target_channel_index: int = 0,
    nbr_channels: int = 1,
    stack_length: Optional[int] = 45,
    correction_vertical: int = 0,
    correction_horizontal: int = 0,
    export: bool = False,
    prefix: str = CORRECTED_PREFIX,
    return_stacks: bool = True,
    progress_callback: Optional[Callable] = None,
) -> Optional[np.ndarray]:
    """
    Correct the channel shift for a single image stack.

    Parameters
    ----------
    stack_path : str
            The path to the image stack.
    target_channel_index : int, optional
            The index of the target channel to be corrected (default is 0).
    nbr_channels : int, optional
            The number of channels in the image stack (default is 1).
    stack_length : int, optional
            The length of the image stack (default is 45).
    correction_vertical : int, optional
            The vertical shift to apply (default is 0).
    correction_horizontal : int, optional
            The horizontal shift to apply (default is 0).
    export : bool, optional
            Whether to export the corrected stack (default is False).
    prefix : str, optional
            The prefix for the exported file name (default is 'Corrected').
    return_stacks : bool, optional
            Whether to return the corrected stack (default is True).
    progress_callback : callable, optional
            A callback function to be called at each step of the process (default is None).

    Returns
    -------
    numpy.ndarray or None
            The corrected stack if `return_stacks` is True, otherwise None.
    """

    if not os.path.exists(stack_path):
        raise FileNotFoundError(f"The stack {stack_path} does not exist... Abort.")

    from tqdm import tqdm
    from scipy.ndimage import shift

    stack_length_auto = auto_load_number_of_frames(stack_path, nbr_channels)
    if stack_length_auto is None and stack_length is None:
        logger.error("Stack length not provided...")
        return None
    if stack_length_auto is not None:
        stack_length = stack_length_auto

    frame_indices = range(0, int(stack_length * nbr_channels), nbr_channels)
    shift_yx = [correction_vertical, correction_horizontal]

    def corrected_frames():
        for k, i in enumerate(tqdm(frame_indices)):
            if progress_callback:
                progress_callback(level="frame", iter=k, total=len(frame_indices))

            frames = load_frames(
                list(np.arange(i, (i + nbr_channels))),
                stack_path,
                normalize_input=False,
            ).astype(float)
            target_img = frames[:, :, target_channel_index].copy()

            if np.percentile(target_img.flatten(), 99.9) == 0.0:
                correction = target_img
            elif np.any(target_img.flatten() != target_img.flatten()):
                # Routine to interpolate NaN for the spline filter then mask it again
                correction = shift(interpolate_nan(target_img), shift_yx)
                correction_nan = shift(target_img, shift_yx, prefilter=False)
                correction[correction_nan != correction_nan] = np.nan
            else:
                correction = shift(target_img, shift_yx)

            frames[:, :, target_channel_index] = correction
            yield frames

    return _write_frames(
        corrected_frames(),
        len(frame_indices),
        stack_path,
        prefix,
        export,
        return_stacks,
    )


def register_stacks(
    experiment: str,
    well_option: Union[str, int, List[Union[str, int]]] = "*",
    position_option: Union[str, int, List[Union[str, int]]] = "*",
    target_channel: str = "channel_name",
    radius: Optional[float] = None,
    tukey_alpha: float = 0.25,
    upsample_factor: int = 10,
    reference: Literal["previous", "first"] = "previous",
    downscale: int = 1,
    highpass_sigma: float = 20.0,
    show_progress_per_well: bool = True,
    show_progress_per_pos: bool = True,
    export: bool = False,
    return_stacks: bool = False,
    movie_prefix: Optional[str] = None,
    export_prefix: str = CORRECTED_PREFIX,
    progress_callback: Optional[Callable] = None,
    source_stacks: Optional[Dict[str, str]] = None,
) -> Optional[List[np.ndarray]]:
    """
    Register the stacks of an experiment against their own drift.

    For each selected position, the drift is estimated on ``target_channel`` by Fourier phase
    cross-correlation of Tukey-windowed frames (see :mod:`celldetective.utils.registration`),
    then the same shift is applied to every channel of the frame. When exporting, the shifts are
    written next to the stack as ``<export_prefix>_<movie>_registration_shifts.csv``
    (``<movie>_registration_shifts.csv`` if the source stack is overwritten).

    Parameters
    ----------
    experiment : str
            The path to the experiment directory.
    well_option : str, int, or list of int, optional
            The option to select specific wells. '*' indicates all wells. Defaults to '*'.
    position_option : str, int, or list of int, optional
            The option to select specific positions. '*' indicates all positions. Defaults to '*'.
    target_channel : str, optional
            The registration channel, on which the drift is estimated.
    radius : float, optional
            Radius in pixels of the disk centred on the image inside which the correlation is
            computed. Structures outside are ignored. If None (default), the full frame is used.
    tukey_alpha : float, optional
            Fraction of the correlation region covered by the Tukey cosine taper (default 0.25).
    upsample_factor : int, optional
            Sub-pixel precision factor of the phase correlation (default 10).
    reference : {"previous", "first"}, optional
            Correlate each frame with the previous frame and accumulate the shifts (default), or
            with the first frame.
    downscale : int, optional
            Estimate the drift on the registration channel reduced by this factor, then apply
            the rescaled shifts at full resolution. 1 (default) disables downscaling.
    highpass_sigma : float, optional
            Flatten the registration channel before the correlation, by subtracting a Gaussian
            blur of this standard deviation in pixels, so that uneven illumination does not pull
            the drift toward zero (default 20). 0 disables it.
    show_progress_per_well : bool, optional
            Whether to show progress for each well (default is True).
    show_progress_per_pos : bool, optional
            Whether to show progress for each position (default is True).
    export : bool, optional
            Whether to export the registered stacks (default is False).
    return_stacks : bool, optional
            Whether to return the registered stacks (default is False).
    movie_prefix : str, optional
            The prefix for the movie files (default is None).
    export_prefix : str, optional
            The prefix for exported stacks (default is 'Corrected'). If None, the source stack is
            overwritten.
    progress_callback : callable, optional
            A callback function to be called at each step of the process (default is None).
    source_stacks : dict, optional
            In a chain of corrections, the stack to read for each position (see
            `first_step_outputs`). A position it does not hold is skipped. Defaults to the movie
            selected by the prefix.

    Returns
    -------
    list of numpy.ndarray or None
            A list of registered stacks if `return_stacks` is True, otherwise None.
    """

    len_movie, movie_prefix, channel_index, nbr_channels = _correction_inputs(
        experiment, target_channel, movie_prefix
    )
    stacks = []

    for _, _, positions in _iter_wells(
        experiment,
        well_option,
        position_option,
        progress_callback=progress_callback,
        show_progress=show_progress_per_well,
    ):
        for pos_path, stack_path, stack_length in _iter_movies(
            positions,
            movie_prefix,
            len_movie,
            progress_callback=progress_callback,
            show_progress=show_progress_per_pos,
            source_stacks=source_stacks,
        ):
            logger.info(
                f"Registering position {extract_position_name(pos_path)} on channel {target_channel}..."
            )
            registered_stack = register_single_stack(
                stack_path,
                registration_channel_index=channel_index,
                nbr_channels=nbr_channels,
                stack_length=stack_length,
                radius=radius,
                tukey_alpha=tukey_alpha,
                upsample_factor=upsample_factor,
                reference=reference,
                downscale=downscale,
                highpass_sigma=highpass_sigma,
                export=export,
                prefix=export_prefix,
                return_stacks=return_stacks,
                progress_callback=progress_callback,
            )

            logger.info("Registration successful.")
            # Only what was written to the position.
            if export:
                _log_preprocessing_step(
                    pos_path,
                    "registration",
                    {
                        "target_channel": target_channel,
                        "radius": radius,
                        "tukey_alpha": tukey_alpha,
                        "upsample_factor": upsample_factor,
                        "reference": reference,
                        "downscale": downscale,
                        "highpass_sigma": highpass_sigma,
                        "movie_prefix": movie_prefix,
                        "export_prefix": export_prefix,
                    },
                )
            if return_stacks:
                stacks.append(registered_stack)
            else:
                del registered_stack
            collect()

    if return_stacks:
        return stacks


def _shift_frame(img: np.ndarray, shift_yx: np.ndarray) -> np.ndarray:
    """
    Translate a 2D frame by a sub-pixel shift, preserving NaN regions.

    Pixels brought in from outside the field are set to 0, like the channel offset correction.
    """

    from scipy.ndimage import shift

    nan_mask = ~np.isfinite(img)
    if np.allclose(shift_yx, 0.0) or not np.any(img, where=~nan_mask):
        return img
    if not np.any(nan_mask):
        return shift(img, shift_yx, order=1, mode="constant", cval=0.0)

    shifted = shift(interpolate_nan(img), shift_yx, order=1, mode="constant", cval=0.0)
    shifted_mask = shift(nan_mask.astype(float), shift_yx, order=1, mode="constant", cval=0.0)
    shifted[shifted_mask > 0.5] = np.nan
    return shifted


def register_single_stack(
    stack_path: str,
    registration_channel_index: int = 0,
    nbr_channels: int = 1,
    stack_length: Optional[int] = None,
    radius: Optional[float] = None,
    tukey_alpha: float = 0.25,
    upsample_factor: int = 10,
    reference: Literal["previous", "first"] = "previous",
    downscale: int = 1,
    highpass_sigma: float = 20.0,
    export: bool = False,
    prefix: Optional[str] = CORRECTED_PREFIX,
    return_stacks: bool = True,
    progress_callback: Optional[Callable] = None,
) -> Optional[np.ndarray]:
    """
    Register a single multichannel stack by phase cross-correlation on one channel.

    The drift is estimated in a first pass that only loads the registration channel. A second
    pass loads each frame, shifts all of its channels and writes or collects the result, so a
    single frame is held in memory at a time when exporting.

    Parameters
    ----------
    stack_path : str
            The path to the image stack.
    registration_channel_index : int, optional
            Index of the channel on which the drift is estimated (default is 0).
    nbr_channels : int, optional
            The number of channels in the image stack (default is 1).
    stack_length : int, optional
            The number of frames, used if it cannot be read from the file.
    radius : float, optional
            Radius in full-scale pixels of the centred correlation disk. None uses the full frame.
    tukey_alpha : float, optional
            Fraction of the correlation region covered by the Tukey taper (default 0.25).
    upsample_factor : int, optional
            Sub-pixel precision factor, in full-scale pixels (default 10).
    reference : {"previous", "first"}, optional
            Reference frame for the correlation (default "previous").
    downscale : int, optional
            Block-averaging factor applied to the registration channel before the correlation.
            The shifts are multiplied back by it and applied to the full-resolution stack.
            1 (default) disables downscaling.
    highpass_sigma : float, optional
            Standard deviation in full-scale pixels of the Gaussian blur subtracted from the
            registration channel before the correlation (default 20). 0 disables it.
    export : bool, optional
            Whether to export the registered stack (default is False).
    prefix : str, optional
            Prefix for the exported file name (default 'Corrected'). If None, the source stack is
            overwritten.
    return_stacks : bool, optional
            Whether to return the registered stack (default is True).
    progress_callback : callable, optional
            A callback function to be called at each step of the process (default is None).

    Returns
    -------
    numpy.ndarray or None
            The registered stack of shape (T, Y, X, C) if `return_stacks` is True, otherwise None.
    """

    if not os.path.exists(stack_path):
        raise FileNotFoundError(f"The stack {stack_path} does not exist... Abort.")

    from celldetective.utils.registration import (
        downscale_frame,
        estimate_drift,
        tukey_window,
    )

    downscale = int(downscale)
    if downscale < 1:
        raise ValueError(f"The downscaling factor must be at least 1, got {downscale}.")
    if upsample_factor < 1:
        raise ValueError(
            f"The upsampling factor must be at least 1, got {upsample_factor}."
        )
    if highpass_sigma < 0:
        raise ValueError(
            f"The flattening radius cannot be negative, got {highpass_sigma}."
        )

    stack_length_auto = auto_load_number_of_frames(stack_path, nbr_channels)
    if stack_length_auto is None and stack_length is None:
        logger.error("Stack length not provided...")
        return None
    if stack_length_auto is not None:
        stack_length = stack_length_auto
    stack_length = int(stack_length)

    def registration_frames():
        for t in range(stack_length):
            frame = load_frames(
                [t * nbr_channels + registration_channel_index],
                stack_path,
                normalize_input=False,
            )[:, :, 0].astype(float)
            yield downscale_frame(frame, downscale)

    # The first frame gives the window shape, then goes back in front of the drift pass.
    frames_iter = registration_frames()
    first_frame = next(frames_iter)
    window = tukey_window(
        first_frame.shape,
        alpha=tukey_alpha,
        radius=None if radius is None else radius / downscale,
    )

    def drift_progress(iter):
        if progress_callback:
            progress_callback(level="frame", iter=iter, total=2 * stack_length)

    shifts = estimate_drift(
        chain([first_frame], frames_iter),
        window,
        reference=reference,
        # keep the requested precision in full-scale pixels
        upsample_factor=upsample_factor * downscale,
        progress_callback=drift_progress,
        highpass_sigma=highpass_sigma / downscale,
    ) * downscale
    logger.info(
        f"Estimated drift: max |dy|={np.abs(shifts[:, 0]).max():.2f} px, max |dx|={np.abs(shifts[:, 1]).max():.2f} px"
    )

    def registered_frames():
        for t in range(stack_length):
            if progress_callback:
                progress_callback(
                    level="frame", iter=stack_length + t, total=2 * stack_length
                )
            i = t * nbr_channels
            frames = load_frames(
                list(np.arange(i, i + nbr_channels)),
                stack_path,
                normalize_input=False,
            ).astype(np.float32)
            for c in range(frames.shape[-1]):
                frames[:, :, c] = _shift_frame(frames[:, :, c], shifts[t])
            yield frames

    registered = _write_frames(
        registered_frames(), stack_length, stack_path, prefix, export, return_stacks
    )

    if export:
        # Named after the output movie, so registrations with different prefixes keep their shifts.
        shifts_path = (
            os.path.splitext(_output_path(stack_path, prefix))[0]
            + "_registration_shifts.csv"
        )
        np.savetxt(
            shifts_path,
            np.column_stack([np.arange(stack_length), shifts]),
            delimiter=",",
            header="FRAME,SHIFT_Y,SHIFT_X",
            comments="",
            fmt=["%d", "%.4f", "%.4f"],
        )

    return registered
