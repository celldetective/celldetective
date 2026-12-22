import re
import logging
from typing import Optional, List, Union, Dict, Any, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("celldetective")


def _remove_invalid_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes invalid columns from a DataFrame.

    This function identifies and removes columns in the DataFrame whose names
    start with "Unnamed", or that contain only NaN values.

    Parameters
    ----------
    df : pandas.DataFrame
            The input DataFrame from which invalid columns will be removed.

    Returns
    -------
    pandas.DataFrame
            A new DataFrame with the invalid columns removed. If no invalid
            columns are found, the original DataFrame is returned unchanged.
    """

    invalid_cols = [c for c in list(df.columns) if c.startswith("Unnamed")]
    if len(invalid_cols) > 0:
        df = df.drop(invalid_cols, axis=1)
    if not df.empty:
        df = df.dropna(axis=1, how="all")
    return df


def _extract_coordinates_from_features(
    df: pd.DataFrame, timepoint: int
) -> pd.DataFrame:
    """
    Re-format coordinates from a regionprops table to tracking/measurement table format.

    Parameters
    ----------
    df : pandas.DataFrame
            A DataFrame containing feature data, including columns for centroids
            (`'centroid-1'` and `'centroid-0'`) and feature classes (`'class_id'`).
    timepoint : int
            The timepoint (frame) to assign to all features. This is used to populate
            the `'FRAME'` column in the output.

    Returns
    -------
    pandas.DataFrame
            A DataFrame containing the extracted coordinates and additional metadata,
            with the following columns:
            - `'POSITION_X'`: X-coordinate of the centroid.
            - `'POSITION_Y'`: Y-coordinate of the centroid.
            - `'class_id'`: The label associated to the cell mask.
            - `'ID'`: A unique identifier for each cell (index-based).
            - `'FRAME'`: The timepoint associated with the features.

    Notes
    -----
    - The function assumes that the input DataFrame contains columns `'centroid-1'`,
      `'centroid-0'`, and `'class_id'`. Missing columns will raise a KeyError.
    - The `'ID'` column is created based on the index of the input DataFrame.
    - This function renames `'centroid-1'` to `'POSITION_X'` and `'centroid-0'`
      to `'POSITION_Y'`.
    """

    coords = df[["centroid-1", "centroid-0", "class_id"]].copy()
    coords["ID"] = np.arange(len(coords))
    coords.rename(
        columns={"centroid-1": "POSITION_X", "centroid-0": "POSITION_Y"}, inplace=True
    )
    coords["FRAME"] = int(timepoint)

    return coords


def _mask_intensity_measurements(df: pd.DataFrame, mask_channels: Optional[List[str]]):
    """
    Removes columns from a DataFrame that match specific channel name patterns.

    This function filters out intensity measurement columns in a DataFrame based on
    specified channel names. It identifies columns containing the channel
    names as substrings and drops them from the DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
            The input DataFrame containing intensity measurement data. Column names should
            include the mask channel names if they are to be filtered.
    mask_channels : list of str or None
            A list of channel names (as substrings) to use for identifying columns
            to remove. If `None`, no filtering is applied, and the original DataFrame is
            returned.

    Returns
    -------
    pandas.DataFrame
            The modified DataFrame with specified columns removed. If no columns match
            the mask channels, the original DataFrame is returned.

    Notes
    -----
    - The function searches for mask channel substrings in column names.
      Partial matches are sufficient to mark a column for removal.
    - If no mask channels are specified (`mask_channels` is `None`), the function
      does not modify the input DataFrame.
    """

    if isinstance(mask_channels, str):
        mask_channels = [mask_channels]

    if mask_channels is not None:

        cols_to_drop = []
        columns = list(df.columns)

        for mc in mask_channels:
            cols_to_remove = [c for c in columns if mc in c]
            cols_to_drop.extend(cols_to_remove)

        if len(cols_to_drop) > 0:
            df = df.drop(cols_to_drop, axis=1)
    return df


def extract_cols_from_table_list(tables: List[str], nrows: int = 1) -> np.ndarray:
    """
    Extracts a unique list of column names from a list of CSV tables.

    Parameters
    ----------
    tables : list of str
            A list of file paths to the CSV tables from which to extract column names.
    nrows : int, optional
            The number of rows to read from each table to identify the columns.
            Default is 1.

    Returns
    -------
    numpy.ndarray
            An array of unique column names found across all the tables.

    Notes
    -----
    - This function reads only the first `nrows` rows of each table to improve performance when dealing with large files.
    - The function ensures that column names are unique by consolidating them using `numpy.unique`.

    Examples
    --------
    >>> tables = ["table1.csv", "table2.csv"]
    >>> extract_cols_from_table_list(tables)
    array(['Column1', 'Column2', 'Column3'], dtype='<U8')
    """

    all_columns = []
    for tab in tables:
        try:
            cols = pd.read_csv(tab, nrows=nrows).columns.tolist()
            all_columns.extend(cols)
        except pd.errors.EmptyDataError:
            logger.debug(f"Skipping empty table file: {tab}")
        except Exception as e:
            logger.warning(f"Error reading {tab}: {e}")

    if len(all_columns) > 0:
        all_columns = np.unique(all_columns)
    else:
        all_columns = np.array([])

    return all_columns


def extract_identity_col(trajectories: pd.DataFrame) -> Optional[str]:
    """
    Determines the identity column name in a DataFrame of trajectories.

    This function checks the provided DataFrame for the presence of a column
    that can serve as the identity column. It first looks for the column
    'TRACK_ID'. If 'TRACK_ID' exists but contains only null values, it checks
    for the column 'ID' instead. If neither column is found, the function
    returns `None` and prints a message indicating the issue.

    Parameters
    ----------
    trajectories : pandas.DataFrame
            A DataFrame containing trajectory data. The function assumes that
            the identity of each trajectory might be stored in either the
            'TRACK_ID' or 'ID' column.

    Returns
    -------
    str or None
            The name of the identity column ('TRACK_ID' or 'ID') if found;
            otherwise, `None`.
    """

    for col in ["TRACK_ID", "ID"]:
        if col in trajectories.columns and not trajectories[col].isnull().all():
            return col

    logger.warning("ID or TRACK_ID column could not be found in the table...")
    return None


def rename_intensity_column(
    df: pd.DataFrame, channels: Union[List[str], np.ndarray]
) -> pd.DataFrame:
    """

    Rename intensity columns in a DataFrame based on the provided channel names.

    Parameters
    ----------
    df : pandas DataFrame
            The DataFrame containing the intensity columns.
    channels : list
            A list of channel names corresponding to the intensity columns.

    Returns
    -------
    pandas DataFrame
            The DataFrame with renamed intensity columns.

    Notes
    -----
    This function renames the intensity columns in a DataFrame based on the provided channel names.
    It searches for columns containing the substring 'intensity' in their names and replaces it with
    the respective channel name. The renaming is performed according to the order of the channels
    provided in the `channels` list.

    It also applies specific renaming rules for tuple properties:

    *   **Center of Mass**:
        *   `_0` -> `_distance`
        *   `_1` -> `_angle`
        *   `_2` -> `_dx`
        *   `_3` -> `_dy`
    *   **Radial Gradient**:
        *   `_0` -> `_slope`
        *   `_1` -> `_intercept`
        *   `_2` -> `_r2`

    Examples
    --------
    >>> data = {'intensity_0': [1, 2, 3], 'intensity_1': [4, 5, 6]}
    >>> df = pd.DataFrame(data)
    >>> channels = ['channel1', 'channel2']
    >>> renamed_df = rename_intensity_column(df, channels)
    # Rename the intensity columns in the DataFrame based on the provided channel names.
    """

    channel_names = np.array(channels)
    channel_indices = np.arange(len(channel_names), dtype=int)
    intensity_cols = [s for s in list(df.columns) if "intensity" in s]

    to_rename = {}

    # Special handling for tuple properties (center_of_mass, radial_gradient)
    tuple_props = ["center_of_mass", "radial_gradient"]

    for k in range(len(intensity_cols)):
        col_name = intensity_cols[k]

        # Check if this is a tuple property
        is_tuple_prop = any(tp in col_name for tp in tuple_props)

        if is_tuple_prop:
            sections = np.array(re.split("-|_", col_name))
            # Extract suffixes
            digits = []
            vals = []
            for s in sections[::-1]:
                if s.isdigit():
                    digits.append(int(s))
                    vals.append(s)
                else:
                    break
            digits = digits[::-1]  # restore order [val, ch] or [val]

            ch_idx = 0
            val_idx = -1

            # Case: Multi-channel tuple (func-val-ch)
            if len(digits) >= 2:
                val_idx = digits[-2]
                ch_idx = digits[-1]
                # Remove last two digits from name parts
                base_sections = sections[:-2]

            # Case: Single-channel tuple (func-val)
            elif len(digits) == 1:
                val_idx = digits[-1]
                ch_idx = 0  # Assume channel 0
                # Remove last digit
                base_sections = sections[:-1]
            else:
                # No digits? Unexpected for tuple prop
                base_sections = sections

            if ch_idx < len(channel_names):
                channel_name = channel_names[ch_idx]
                new_name = "_".join(list(base_sections))
                new_name = new_name.replace("intensity", channel_name)

                # Apply value suffixes
                if "center_of_mass" in col_name:
                    is_edge = "edge" in col_name
                    base = "edge_center_of_mass" if is_edge else "center_of_mass"

                    if val_idx == 0:
                        suffix = "_distance"
                    elif val_idx == 1:
                        suffix = "_angle"
                    elif val_idx == 2:
                        suffix = "_dx"
                    elif val_idx == 3:
                        suffix = "_dy"
                    else:
                        suffix = f"_{val_idx}"

                    new_name = new_name.replace(
                        "center_of_mass_displacement", base + suffix
                    )
                    new_name = new_name.replace("center_of_mass", base + suffix)

                elif "radial_gradient" in col_name:
                    if val_idx == 0:
                        new_name = new_name.replace(
                            "radial_gradient", "radial_intensity_slope"
                        )
                    elif val_idx == 1:
                        new_name = new_name.replace(
                            "radial_gradient", "radial_intensity_intercept"
                        )
                    elif val_idx == 2:
                        new_name = new_name.replace(
                            "radial_gradient", "radial_intensity_r2"
                        )

                to_rename.update({col_name: new_name})
                continue

        # Generic handling for scalar properties (existing logic)
        sections = np.array(re.split("-|_", col_name))
        test_digit = np.array([False for s in sections])
        for j, s in enumerate(sections):
            if str(s).isdigit():
                if int(s) < len(channel_names):
                    test_digit[j] = True

        if np.any(test_digit):
            index = int(sections[np.where(test_digit)[0]][-1])
        else:
            continue

        channel_name = channel_names[np.where(channel_indices == index)[0]][0]
        new_name = np.delete(sections, np.where(test_digit)[0])
        new_name = "_".join(list(new_name))
        new_name = new_name.replace("intensity", channel_name)
        new_name = new_name.replace("-", "_")
        new_name = new_name.replace("_nanmean", "_mean")

        to_rename.update({col_name: new_name})

    df = df.rename(columns=to_rename)
    return df


def remove_redundant_features(
    features: List[str],
    reference_features: List[str],
    channel_names: Optional[List[str]] = None,
) -> List[str]:
    """

    Remove redundant features from a list of features based on a reference feature list.

    Parameters
    ----------
    features : list
            The list of features to be filtered.
    reference_features : list
            The reference list of features.
    channel_names : list or None, optional
            The list of channel names. If provided, it is used to identify and remove redundant intensity features.
            Default is None.

    Returns
    -------
    list
            The filtered list of features without redundant entries.

    Notes
    -----
    This function removes redundant features from the input list based on a reference list of features. Features that
    appear in the reference list are removed from the input list. Additionally, if the channel_names parameter is provided,
    it is used to identify and remove redundant intensity features. Intensity features that have the same mode (e.g., 'mean',
    'min', 'max') as any of the channel names in the reference list are also removed.

    Examples
    --------
    >>> features = ['area', 'intensity_mean', 'intensity_max', 'eccentricity']
    >>> reference_features = ['area', 'eccentricity']
    >>> filtered_features = remove_redundant_features(features, reference_features)
    >>> filtered_features
    ['intensity_mean', 'intensity_max']

    >>> channel_names = ['brightfield', 'channel1', 'channel2']
    >>> filtered_features = remove_redundant_features(features, reference_features, channel_names)
    >>> filtered_features
    ['area', 'eccentricity']

    """

    to_remove = set()

    for f in features:

        if f in reference_features:
            to_remove.add(f)

        if ("intensity" in f) and (channel_names is not None):

            mode = f.split("_")[-1]
            pattern = [a + "_" + mode for a in channel_names]

            for p in pattern:
                if p in reference_features:
                    to_remove.add(f)

    return [f for f in features if f not in to_remove]


def remove_trajectory_measurements(
    trajectories: pd.DataFrame,
    column_labels: Dict[str, str] = {
        "track": "TRACK_ID",
        "time": "FRAME",
        "x": "POSITION_X",
        "y": "POSITION_Y",
    },
) -> pd.DataFrame:
    """
    Clear a measurement table, while keeping the tracking information.

    Parameters
    ----------
    trajectories : pandas.DataFrame
            The measurement table where each line is a cell at a timepoint and each column a tracking feature or measurement.
    column_labels : dict, optional
            The column labels to use in the output DataFrame. Default is {'track': "TRACK_ID", 'time': 'FRAME', 'x': 'POSITION_X', 'y': 'POSITION_Y'}.


    Returns
    -------
    pandas.DataFrame
            A filtered DataFrame containing only the tracking columns.

    Examples
    --------
    >>> trajectories_df = pd.DataFrame({
    ...     'TRACK_ID': [1, 1, 2],
    ...     'FRAME': [0, 1, 0],
    ...     'POSITION_X': [100, 105, 200],
    ...     'POSITION_Y': [150, 155, 250],
    ...     'area': [10,100,100],  # Additional column to be removed
    ... })
    >>> filtered_df = remove_trajectory_measurements(trajectories_df)
    >>> print(filtered_df)
    #   pd.DataFrame({
    #    'TRACK_ID': [1, 1, 2],
    #    'FRAME': [0, 1, 0],
    #    'POSITION_X': [100, 105, 200],
    #    'POSITION_Y': [150, 155, 250],
    #    })
    """

    tracks = trajectories.copy()

    columns_to_keep = [
        column_labels["track"],
        column_labels["time"],
        column_labels["x"],
        column_labels["y"],
        column_labels["x"] + "_um",
        column_labels["y"] + "_um",
        "class_id",
        "t",
        "state",
        "generation",
        "root",
        "parent",
        "ID",
        "t0",
        "class",
        "status",
        "class_color",
        "status_color",
        "class_firstdetection",
        "t_firstdetection",
        "status_firstdetection",
        "velocity",
    ]
    cols = list(tracks.columns)
    for c in columns_to_keep:
        if c not in cols:
            columns_to_keep.remove(c)

    keep = [x for x in columns_to_keep if x in cols]
    tracks = tracks[keep]

    return tracks


# Columns describing the experiment, well and position of a cell rather than
# measured on it: kept as they are when collapsing a table.
TABLE_METADATA_COLUMNS = [
    "well_index",
    "well_name",
    "well_number",
    "well_alias",
    "pos_name",
    "position",
    "well",
    "cell_type",
    "concentration",
    "antibody",
    "pharmaceutical_agent",
]

# Columns that keep one value per cell or pair when collapsing a table.
STATIC_COLUMNS = TABLE_METADATA_COLUMNS + [
    "status",
    "t0",
    "class",
    "TRACK_ID",
    "neighbor_population",
    "reference_population",
    "NEIGHBOR_ID",
    "REFERENCE_ID",
    "FRAME",
]

#: The prefixes of the counts of neighbors a neighborhood writes in the table of its reference cells.
COUNT_PREFIXES = ("inclusive_count_", "intermediate_count_", "exclusive_count_")


def neighborhood_name(neighborhood: str) -> str:
    """The neighborhood column from any of its derived column names."""
    for prefix in ("status_", *COUNT_PREFIXES):
        if neighborhood.startswith(prefix):
            return neighborhood[len(prefix):]
    return neighborhood


def pair_keys(df: pd.DataFrame) -> List[str]:
    """The columns telling the pairs of a pair table apart."""
    keys = [c for c in ("position", "reference_population", "neighbor_population") if c in df.columns]
    return keys + ["REFERENCE_ID", "NEIGHBOR_ID"]


def collapse_trajectories_by_status(
    df: pd.DataFrame,
    status: Optional[str] = None,
    projection: str = "mean",
    population: str = "effectors",
    groupby_columns: List[str] = ["position", "TRACK_ID"],
) -> Optional[pd.DataFrame]:
    """
    Collapse trajectories based on status.

    Parameters
    ----------
    df : DataFrame
        Tracking data.
    status : str, optional
        Status column name. Default is None.
    projection : str, optional
        Projection method (e.g., "mean"). Default is "mean".
    population : str, optional
        Population name. Default is "effectors".
    groupby_columns : list, optional
        Columns to group by. Default is ["position", "TRACK_ID"].

    Returns
    -------
    DataFrame or None
        Collapsed dataframe, or None if invalid status.
    """

    static_columns = [c for c in STATIC_COLUMNS if c in df.columns]

    if status is None or status not in list(df.columns):
        logger.warning("Invalid status selection...")
        return None

    df = df.dropna(subset=[status], ignore_index=True)
    unique_statuses = np.unique(df[status].to_numpy())

    df_sections = []
    for s in unique_statuses:
        subtab = df.loc[df[status] == s, :]
        grouped = subtab.groupby(groupby_columns)
        # The text columns are dropped: the static ones are added back below.
        subtab_projected = getattr(grouped, projection)(numeric_only=True)
        frame_duration = grouped.size().to_numpy()
        for c in static_columns:
            try:
                subtab_projected[c] = grouped[c].apply(
                    lambda x: x.unique()[0]
                )
            except Exception as e:
                logger.warning(f"Column projection failed: {e}")
        subtab_projected["duration_in_state"] = frame_duration
        df_sections.append(subtab_projected)

    group_table = pd.concat(df_sections, axis=0, ignore_index=True)
    if population == "pairs":
        for col in [
            "duration_in_state",
            status,
            "neighbor_population",
            "reference_population",
            "NEIGHBOR_ID",
            "REFERENCE_ID",
        ]:
            first_column = group_table.pop(col)
            group_table.insert(0, col, first_column)
    else:
        for col in ["duration_in_state", status, "TRACK_ID"]:
            first_column = group_table.pop(col)
            group_table.insert(0, col, first_column)

    group_table.pop("FRAME")
    group_table = group_table.sort_values(
        by=groupby_columns + [status], ignore_index=True
    )
    group_table = group_table.reset_index(drop=True)

    return group_table


def collapse_pairs_by_episode(
    pairs: pd.DataFrame,
    neighborhood: str,
    max_gap: int = 0,
    projection: str = "mean",
) -> pd.DataFrame:
    """
    Collapse a pair table into one row per contact episode.

    An episode is a run of consecutive frames where the pair is in the
    neighborhood (``status_<neighborhood> == 1``). Like the collapse of a
    track, each measurement of the pair is reduced over the frames of the
    episode in contact.

    Parameters
    ----------
    pairs : pandas.DataFrame
        Pair table, with ``REFERENCE_ID``, ``NEIGHBOR_ID``, ``FRAME`` and the
        status column of the neighborhood; ``position`` and the populations
        are used to tell pairs apart when present.
    neighborhood : str
        The neighborhood, e.g. ``neighborhood_(targets-effectors)_contact_0_px``,
        or its ``status_`` column.
    max_gap : int, optional
        Contacts interrupted for up to this many frames are one episode, so
        that a frame missed by the segmentation does not cut it. Default is 0.
    projection : str, optional
        Reduction of the measurements over the episode: ``mean``, ``median``,
        ``min``, ``max``, ``sum``, ``first`` or ``last``. Default is ``mean``.

    Returns
    -------
    pandas.DataFrame
        One row per episode: the pair keys, ``episode`` (its rank for the
        pair, from 1), ``t_start`` and ``t_end`` (first and last frames in
        contact), ``duration`` (``t_end - t_start + 1`` frames, bridged gaps
        included), ``frames_in_contact``, ``gap_before`` (frames since the
        previous episode of the pair, NaN for the first one),
        ``left_censored`` and ``right_censored`` (the episode touches the
        first or last frame the pair is seen, so its duration is a lower
        bound), the columns describing the pair and the reduced measurements.
    """
    status = f"status_{neighborhood_name(neighborhood)}"
    if status not in pairs.columns:
        raise KeyError(f"Column {status} not found in the pair table.")

    keys = pair_keys(pairs)
    static = [
        c for c in TABLE_METADATA_COLUMNS + ["reference_tracked", "neighbors_tracked"]
        if c in pairs.columns and c not in keys
    ]
    # Statuses, classes and event times of neighborhoods are per pair, not
    # measured over an episode.
    measured = [
        c
        for c in pairs.select_dtypes(include="number").columns
        if c not in keys + static + ["FRAME"]
        and not c.startswith(("status_", "class_", "t0_", "t_"))
    ]
    columns = keys + static + ["episode", "t_start", "t_end", "duration", "frames_in_contact",
                               "gap_before", "left_censored", "right_censored"] + measured

    data = pairs.dropna(subset=["REFERENCE_ID", "NEIGHBOR_ID"]).sort_values(keys + ["FRAME"])
    seen = data.groupby(keys)["FRAME"].agg(first_seen="min", last_seen="max")
    touching = data[data[status] == 1].copy()
    if touching.empty:
        return pd.DataFrame(columns=columns)

    # A new episode starts at the first contact of a pair or after a gap.
    step = touching.groupby(keys)["FRAME"].diff()
    touching["episode"] = (step.isna() | (step > max_gap + 1)).astype(int)
    touching["episode"] = touching.groupby(keys)["episode"].cumsum()

    per_episode = touching.groupby(keys + ["episode"])
    episodes = per_episode["FRAME"].agg(t_start="min", t_end="max", frames_in_contact="size")
    if static:
        episodes = episodes.join(per_episode[static].first())
    if measured:
        episodes = episodes.join(per_episode[measured].agg(projection))
    episodes = episodes.reset_index().merge(seen.reset_index(), on=keys)

    episodes["duration"] = episodes["t_end"] - episodes["t_start"] + 1
    episodes["gap_before"] = episodes["t_start"] - episodes.groupby(keys)["t_end"].shift() - 1
    episodes["left_censored"] = episodes["t_start"] == episodes["first_seen"]
    episodes["right_censored"] = episodes["t_end"] == episodes["last_seen"]
    return episodes[columns]


def tracks_to_btrack(
    df: pd.DataFrame, exclude_nans: bool = False
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[Any, Any]]:
    """
    Converts a dataframe of tracked objects into the bTrack output format.
    The function prepares tracking data, properties, and an empty graph structure for further processing.

    Parameters
    ----------
    df : pandas.DataFrame
            A dataframe containing tracking information. The dataframe must have columns for `TRACK_ID`,
            `FRAME`, `POSITION_Y`, `POSITION_X`, and `class_id` (among others).

    exclude_nans : bool, optional, default=False
            If True, rows with NaN values in the `class_id` column will be excluded from the dataset.
            If False, the dataframe will retain all rows, including those with NaN in `class_id`.

    Returns
    -------
    data : numpy.ndarray
            A 2D numpy array containing the tracking data with columns `[TRACK_ID, FRAME, z, POSITION_Y, POSITION_X]`.
            The `z` column is set to zero for all rows.

    properties : dict
            A dictionary where keys are property names (e.g., 'FRAME', 'state', 'generation', etc.) and values are numpy arrays
            containing the corresponding values from the dataframe.

    graph : dict
            An empty dictionary intended to store graph-related information for the tracking data. It can be extended
            later to represent relationships between different tracking objects.

    Notes
    -----
    - The function assumes that the dataframe contains specific columns: `TRACK_ID`, `FRAME`, `POSITION_Y`, `POSITION_X`,
      and `class_id`. These columns are used to construct the tracking data and properties.
    - The `z` coordinate is set to 0 for all tracks since the function does not process 3D data.
    - This function is useful for transforming tracking data into a format that can be used by tracking graph algorithms.

    Example
    -------
    >>> data, properties, graph = tracks_to_btrack(df, exclude_nans=True)

    """

    graph = {}
    if exclude_nans:
        df.dropna(subset="class_id", inplace=True)
        df.dropna(subset="TRACK_ID", inplace=True)

    df["z"] = 0.0
    data = df[["TRACK_ID", "FRAME", "z", "POSITION_Y", "POSITION_X"]].to_numpy()

    df["dummy"] = False
    prop_cols = ["FRAME", "state", "generation", "root", "parent", "dummy", "class_id"]
    properties = {}
    for col in prop_cols:
        properties.update({col: df[col].to_numpy()})

    return data, properties, graph
