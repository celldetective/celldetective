"""
What affects the hazard of an event of the cells (their death, say).

These tools relate an event of each cell to quantities that may change its
hazard frame by frame: the contacts it receives (with effectors, say, from
the neighborhood counts and the pair table), its own measurements (area,
intensities...) and the conditions of its well (a concentration...):

-   :func:`~celldetective.utils.data_cleaning.collapse_pairs_by_episode`
    (also in the table UI, as a collapse of the pairs) splits the contacts of
    each pair into episodes with a start, an end and a duration;
    :func:`episode_outcomes` tells, for each episode, whether the reference
    cell had the event within a time window, and
    :func:`binned_event_fraction` how often it did per class of episode
    duration: a dose-response.
-   :func:`time_varying_table` writes the long table of a survival analysis
    with time-varying covariates: one row per cell and frame interval
    ``(start, stop]``, holding the covariates of the cell up to the start of
    the interval (its contact exposure, its measurements...) and whether the
    event happened in it.
-   :func:`event_rates` reads the event rate per interval off it at each
    level of a covariate (out of contact and in contact, by number of
    neighbors...), absolute and without a model, with the probability of the
    event in excess of a baseline level.
-   :func:`fit_hazard` fits a Cox proportional-hazards model to it,
    and :func:`fit_hazard_per_neighborhood` repeats the fit for several
    neighborhoods, e.g. contact distances.
-   :func:`fit_hazard_per_lag` repeats it for several lags between the
    exposure and the event, and :func:`peak_lag` reads the delay between a
    lethal hit and the death off the peak of the hazard ratio.

The exposure of an interval only uses what happened before it, so that a cell
which dies early is not counted as little exposed because it died (the
immortal-time bias of comparing survival between groups of cells formed by
their total contact time). An optional lag accounts for the delay between a
lethal hit and the moment the death is seen.

Examples
--------
>>> table = time_varying_table(df_targets, "neighborhood_(targets-effectors)_contact_0_px", "death")
>>> fitter, summary = fit_hazard(table, ["in_contact", "cumulative_contact"])
"""

import warnings
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from celldetective import get_logger
from celldetective.utils.data_cleaning import COUNT_PREFIXES, neighborhood_name
from celldetective.utils.maths import wilson_interval

logger = get_logger(__name__)

#: Covariates computed by :func:`time_varying_table`, with what they hold.
CONTACT_COVARIATES: Dict[str, str] = {
    "in_contact": "1 when the cell has at least one neighbor, else 0",
    "n_neighbors": "number of neighbors",
    "weighted_neighbors": "neighbors, each counted 1 / the number of reference cells it touches",
    "cumulative_contact": "time spent with at least one neighbor so far",
    "ongoing_contact": "time since the current contact began, 0 out of contact",
}

#: The contact covariates that are a quantity per frame (the others accumulate over time).
PER_FRAME_CONTACT = ("in_contact", "n_neighbors", "weighted_neighbors")

_DURATION_UNITS = {"frame": None, "min": 1.0, "h": 60.0}


def contact_exposure(table: pd.DataFrame, neighborhood: str, covariate: str = "in_contact") -> pd.Series:
    """
    What each frame of a cell adds to a clock of contact, e.g. for
    ``compute_survival(..., exposure=...)`` in :mod:`celldetective.events`:
    ``in_contact`` (1 with at least one neighbor, else 0), ``n_neighbors``
    or ``weighted_neighbors`` (see :data:`CONTACT_COVARIATES`), from the
    counts of the neighborhood, a missing count counting as 0.
    """
    neighborhood = neighborhood_name(neighborhood)
    if covariate not in PER_FRAME_CONTACT:
        raise ValueError(f"{covariate} is not a quantity per frame: one of {PER_FRAME_CONTACT}.")
    prefix = "intermediate_count_" if covariate == "weighted_neighbors" else "inclusive_count_"
    counts = table[prefix + neighborhood].fillna(0).astype(float)
    return (counts > 0).astype(int) if covariate == "in_contact" else counts


def event_name(event: str) -> str:
    """``death`` from ``death``, ``t_death`` or ``class_death``."""
    for prefix in ("t_", "class_"):
        if event.startswith(prefix):
            event = event[len(prefix):]
    return event


def _event_columns(event: str) -> Tuple[str, str]:
    """``(class_<event>, t_<event>)`` from ``death``, ``t_death`` or ``class_death``."""
    event = event_name(event)
    return f"class_{event}", f"t_{event}"


def neighborhoods_of(columns: Sequence[str]) -> list:
    """The neighborhoods computed for a table, from its columns."""
    return [neighborhood_name(c) for c in columns if c.startswith("inclusive_count_neighborhood")]


def neighborhood_distance(neighborhood: str) -> float:
    """The distance in pixels in the name of a neighborhood, NaN if none."""
    from celldetective.relative_measurements import extract_neighborhood_settings

    try:
        return float(extract_neighborhood_settings(neighborhood_name(neighborhood))["distance"])
    except Exception:
        return np.nan


def _time_scale(frame_to_min: float, unit: str) -> float:
    if unit not in _DURATION_UNITS:
        raise ValueError(f"Unknown duration unit {unit!r}; use one of {list(_DURATION_UNITS)}.")
    minutes = _DURATION_UNITS[unit]
    return 1.0 if minutes is None else frame_to_min / minutes


def _reference_events(reference: pd.DataFrame, event: str) -> pd.DataFrame:
    """Per reference cell: the event time (NaN when it did not happen) and
    the last frame it is seen. Cells whose event happened before they were
    observed (class 2) are left out, as in :func:`time_varying_table`."""
    class_col, time_col = _event_columns(event)
    keys = (["position"] if "position" in reference.columns else []) + ["TRACK_ID"]
    agg = reference.groupby(keys).agg(
        t_event=(time_col, "first"),
        last_frame=("FRAME", "max"),
        **({"class_event": (class_col, "first")} if class_col in reference.columns else {}),
    )
    if "class_event" in agg.columns:
        agg = agg[agg["class_event"] != 2].copy()
        happened = (agg["t_event"] >= 0) & (agg["class_event"].isna() | (agg["class_event"] == 0))
    else:
        happened = agg["t_event"] >= 0
    agg["t_event"] = agg["t_event"].where(happened)
    return agg.reset_index().rename(columns={"TRACK_ID": "REFERENCE_ID"})


def episode_outcomes(
    episodes: pd.DataFrame,
    reference: pd.DataFrame,
    event: str,
    window: int,
    align: str = "end",
) -> pd.DataFrame:
    """
    Whether the reference cell had the event within ``window`` frames of each
    contact episode.

    Parameters
    ----------
    episodes : pandas.DataFrame
        Output of :func:`~celldetective.utils.data_cleaning.collapse_pairs_by_episode`.
    reference : pandas.DataFrame
        Table of the reference population, with ``TRACK_ID``, ``FRAME`` and
        the event columns.
    event : str
        The event, e.g. ``death`` for ``class_death`` and ``t_death``.
    window : int
        Number of frames after the alignment frame in which the event counts.
    align : {"end", "start"}
        ``end`` (default): the event is looked for after the end of the
        episode, among cells alive then; the duration is fully observed but
        a cell dying during the contact is left out. ``start``: the event is
        looked for from the start of the episode, among cells alive then;
        the cells dying during the contact count, but their contact may have
        been cut short by the death, which then shortens long contacts.

    Returns
    -------
    pandas.DataFrame
        The episodes kept (the cell alive at the alignment frame and seen for
        the whole window, or having the event in it), with ``t_event`` and
        ``outcome`` (1 when the event happened in the window).
    """
    if align not in ("end", "start"):
        raise ValueError("align must be 'end' or 'start'.")
    events = _reference_events(reference, event)
    keys = (["position"] if "position" in episodes.columns and "position" in events.columns else []) + ["REFERENCE_ID"]
    merged = episodes.merge(events, on=keys, how="inner")
    t0 = merged["t_end"] if align == "end" else merged["t_start"]
    alive = ~(merged["t_event"] <= t0)
    happened = (merged["t_event"] > t0) & (merged["t_event"] <= t0 + window)
    observed = merged["last_frame"] >= t0 + window
    kept = merged[alive & (happened | observed)].copy()
    kept["outcome"] = happened[kept.index].astype(int)
    return kept.drop(columns=["last_frame", "class_event"], errors="ignore")


def binned_event_fraction(
    outcomes: pd.DataFrame,
    bins: Sequence[float],
    column: str = "duration",
) -> pd.DataFrame:
    """
    Fraction of episodes followed by the event, per class of ``column``, with
    a 95% Wilson interval.

    Parameters
    ----------
    outcomes : pandas.DataFrame
        Output of :func:`episode_outcomes`.
    bins : sequence of float
        Bin edges, intervals closed on the left.
    column : str
        The episode property to bin, ``duration`` by default.

    Returns
    -------
    pandas.DataFrame
        ``bin``, ``n``, ``events``, ``fraction``, ``ci_lower``, ``ci_upper``.
    """
    cut = pd.cut(outcomes[column], bins=list(bins), right=False)
    grouped = outcomes.groupby(cut, observed=False)["outcome"]
    n = grouped.size()
    k = grouped.sum()
    lower, upper = wilson_interval(k.to_numpy(), n.to_numpy())
    with np.errstate(invalid="ignore", divide="ignore"):
        fraction = k.to_numpy() / n.to_numpy()
    return pd.DataFrame(
        {
            "bin": n.index.astype(str),
            "n": n.to_numpy(),
            "events": k.to_numpy(),
            "fraction": fraction,
            "ci_lower": lower,
            "ci_upper": upper,
        }
    )


def _bin_edges(values: pd.Series, bins, max_levels: int) -> Optional[np.ndarray]:
    """None for one bin per value, when there are at most ``max_levels``,
    else the edges of ``max_levels`` bins of equal counts; ``bins`` gives
    their number or their edges (closed on the left) instead."""
    if bins is None and values.nunique() <= max_levels:
        return None
    if bins is None or np.isscalar(bins):
        edges = np.unique(np.quantile(values, np.linspace(0, 1, int(bins or max_levels) + 1)))
        # The largest value in the last bin, a single value in a bin of its own.
        return np.append(edges[: max(1, len(edges) - 1)], np.inf)
    return np.asarray(bins, dtype=float)


def _distinct_labels(values) -> list:
    """The values as in :func:`format_condition`, with more digits when that
    would write two of them the same."""
    labels = [format_condition(v) for v in values]
    for digits in (9, 12, 17):
        if len(set(labels)) == len(labels):
            break
        labels = [f"{v:.{digits}g}" for v in values]
    return labels


def _apply_bins(values: pd.Series, edges: Optional[np.ndarray]) -> Tuple[pd.Series, list]:
    """The label of the bin of each value (NaN out of the bins) and the
    labels of the bins in order."""
    if edges is None:
        levels = np.sort(values.unique())
        labels = _distinct_labels(levels)
        return values.map(dict(zip(levels, labels))), labels
    cut = pd.cut(values, bins=edges, right=False)
    bins = cut.cat.categories
    ends = np.unique([*bins.left, *bins.right])
    text = dict(zip(ends, _distinct_labels(ends)))
    labels = [f"[{text[i.left]}, {text[i.right]})" for i in bins]
    return cut.cat.rename_categories(labels).astype(object), labels


def _excess_interval(lower: np.ndarray, upper: np.ndarray, rate: np.ndarray, base: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    The 95% interval of the excess ``1 - (1 - rate) / (1 - baseline rate)`` of
    each level, from the intervals of the rates (``lower``, ``upper``), by the
    method of variance estimates recovery for a ratio (Donner and Zou, 2012).

    Resampling the cells instead gives a level without any event no uncertainty at
    all, and it would look below the baseline whenever a few events are missing.
    NaN for an empty level, 0 for the baseline itself, and no lower bound when
    the rate of the baseline can be 1.
    """
    stays, low, high = 1 - rate, 1 - upper, 1 - lower
    ref, ref_low, ref_high = stays[base], low[base], high[base]
    product = stays * ref
    with np.errstate(invalid="ignore", divide="ignore"):
        smallest = (product - np.sqrt(product**2 - low * ref_high * (2 * stays - low) * (2 * ref - ref_high))) / (
            ref_high * (2 * ref - ref_high))
        largest = (product + np.sqrt(product**2 - high * ref_low * (2 * stays - high) * (2 * ref - ref_low))) / (
            ref_low * (2 * ref - ref_low))
    excess_lower, excess_upper = 1 - largest, 1 - smallest
    excess_lower[~np.isfinite(excess_lower)] = np.nan
    excess_upper[~np.isfinite(excess_upper)] = np.nan
    excess_lower[base] = excess_upper[base] = 0.0
    return excess_lower, excess_upper


def _covariate_rates(table, covariate, bins, baseline, max_levels) -> Optional[pd.DataFrame]:
    """The rows of :func:`event_rates` for one covariate in one table; None without a value of it in the bins."""
    table = table.dropna(subset=[covariate])
    if table.empty:
        return None
    values = table[covariate].astype(float)
    edges = _bin_edges(values, bins, max_levels)
    binned, labels = _apply_bins(values, edges)
    kept = binned.notna().to_numpy()
    table, binned = table[kept], binned[kept]
    if table.empty:
        return None
    b = pd.Categorical(binned, categories=labels).codes
    intervals = np.bincount(b, minlength=len(labels)).astype(float)
    events = np.bincount(b, weights=table["event"].to_numpy(dtype=float), minlength=len(labels))
    cells = table["cell"].groupby(b).nunique().reindex(range(len(labels)), fill_value=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = events / intervals
    lower, upper = wilson_interval(events, intervals)

    if baseline is None:
        base = int(np.flatnonzero(intervals > 0)[0])
    else:
        if baseline in labels:
            label = baseline
        elif edges is None:  # by value: the labels of close levels have more digits than one level alone
            label = dict(zip(np.sort(values.unique()), labels)).get(float(baseline))
        else:
            label = _apply_bins(pd.Series([float(baseline)]), edges)[0].iloc[0]
        if label not in labels:
            raise ValueError(f"The baseline {baseline} is in no bin of {covariate}.")
        base = labels.index(label)

    with np.errstate(invalid="ignore", divide="ignore"):
        excess = 1 - (1 - rate) / (1 - rate[base])
    excess_lower, excess_upper = _excess_interval(lower, upper, rate, base)
    value = pd.Series(table[covariate].to_numpy(dtype=float)).groupby(b).mean()
    return pd.DataFrame({
        "covariate": covariate,
        "bin": labels,
        "value": value.reindex(range(len(labels))).to_numpy(),
        "cells": cells.to_numpy(),
        "intervals": intervals.astype(int),
        "events": events.astype(int),
        "rate": rate,
        "ci_lower": lower,
        "ci_upper": upper,
        "baseline": np.arange(len(labels)) == base,
        "excess": excess,
        "excess_ci_lower": excess_lower,
        "excess_ci_upper": excess_upper,
    })


def event_rates(
    long_table: pd.DataFrame,
    covariates,
    bins=None,
    baseline=None,
    split_by: Optional[str] = None,
    max_levels: int = 12,
) -> pd.DataFrame:
    """
    The event rate per interval of a long table against the level of a
    covariate: what fraction of the frames spent at each level ends with
    the event, e.g. the death rate out of contact and in contact, by number
    of neighbors, by age of the contact or by a measurement of the cell.

    Unlike the hazard ratio of :func:`fit_hazard`, the rates are absolute
    and make no assumption on the shape of the effect: a threshold (a
    contact that only kills once mature), a saturation or a cooperation
    between neighbors show as they are. Each level is also compared with a
    ``baseline`` level (out of contact, say): with the baseline acting
    alone at every level, the probability that the excess causes the event
    in an interval is ``1 - (1 - rate) / (1 - baseline rate)``, e.g. the
    probability that a frame of contact kills, the deaths from other causes
    set aside.

    Parameters
    ----------
    long_table : pandas.DataFrame
        Output of :func:`time_varying_table`, with ``cell`` and ``event``,
        possibly filtered (e.g. the intervals in contact only, for the
        rates by age of the contact).
    covariates : str or sequence of str
        Columns of the long table to bin the intervals by.
    bins : int or sequence of float, optional
        By default, one bin per value of a covariate with at most
        ``max_levels`` values (contact, number of neighbors), else
        ``max_levels`` bins of equal counts; a number of bins of equal
        counts, or their edges (closed on the left, ``inf`` for an open
        last bin), instead.
    baseline : optional
        The level the others are compared with: a value of the covariate,
        or the label of its bin; by default the first bin (the lowest
        values).
    split_by : str, optional
        A column of the long table (a condition of the wells, say): the
        rates are computed for each of its values.
    max_levels : int, optional
        See ``bins``.

    Returns
    -------
    pandas.DataFrame
        One row per covariate (and condition) and bin: ``covariate``,
        ``bin``, ``value`` (the mean of the covariate in the bin),
        ``cells``, ``intervals``, ``events``, ``rate`` with its Wilson 95%
        interval (``ci_lower``, ``ci_upper``), ``baseline`` (whether the
        bin is the baseline), ``excess`` with its 95% interval
        (``excess_ci_lower``, ``excess_ci_upper``), combined from those of
        the rate and of the baseline rate.

    Notes
    -----
    The intervals take the cells as independent: they do not hold the
    variation between wells or experiments.
    """
    covariates = [covariates] if isinstance(covariates, str) else list(covariates)
    for col in ["cell", "event", *covariates, *([split_by] if split_by else [])]:
        if col not in long_table.columns:
            raise KeyError(f"Column {col} not found in the long table.")
    groups = _condition_groups(long_table, split_by)
    results = []
    for covariate in covariates:
        for condition, table in groups:
            result = _covariate_rates(table, covariate, bins, baseline, max_levels)
            if result is None:
                continue
            if split_by is not None:
                result.insert(0, "condition", _condition_label(split_by, condition))
            results.append(result)
    if not results:
        raise ValueError("No interval with a value of the covariates in the bins.")
    return pd.concat(results, ignore_index=True)


def time_varying_table(
    reference: pd.DataFrame,
    neighborhood: Optional[str],
    event: str,
    origin: Optional[str] = None,
    lag: int = 0,
    frame_to_min: float = 1.0,
    duration_unit: str = "min",
    extra_covariates: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    The long table of a survival analysis with time-varying contact exposure.

    Each tracked reference cell is followed frame by frame from its origin
    until its event or the end of its track. The interval ``(t, t + 1]``
    gets one row: the exposure of the cell at frame ``t - lag`` (what it had
    received by then) and ``event = 1`` when the event happened in the
    interval, at most once per cell, on its last row.

    Parameters
    ----------
    reference : pandas.DataFrame
        Table of the reference population, with ``TRACK_ID``, ``FRAME``, the
        ``inclusive_count_`` column of the neighborhood (``intermediate_count_``
        too for ``weighted_neighbors``) and the event columns; ``position``
        and ``well`` are kept when present.
    neighborhood : str or None
        The neighborhood, e.g. ``neighborhood_(targets-effectors)_contact_0_px``.
        None for a population without neighborhood: the long table then only
        carries the ``extra_covariates``, measurements of the cell or
        conditions of its well, and no contact covariate.
    event : str
        The event, e.g. ``death`` for ``class_death`` (0 when it happened,
        1 when it did not, 2 when it happened before the observation) and
        ``t_death``.
    origin : str, optional
        Column of the time each cell starts to be followed (e.g.
        ``t_firstdetection``); by default its first frame.
    lag : int, optional
        Frames between the exposure and the interval it explains. The first
        ``lag`` frames of each cell have no exposure yet and are left out.
    frame_to_min : float, optional
        Duration of a frame in minutes.
    duration_unit : {"min", "h", "frame"}
        Unit of ``start``, ``stop`` and of the contact durations.
    extra_covariates : sequence of str, optional
        Other columns of the reference table to carry as covariates, lagged
        like the others: contact-site intensities (``contact_*``), whose
        missing values (no contact) become 0, or any measurement of the cell
        (area, intensity, ...), whose missing values (a frame where the cell
        was not detected) take the last value measured.

    Returns
    -------
    pandas.DataFrame
        ``cell`` (one id per cell, positions included), the ``position``,
        ``well`` and ``TRACK_ID`` of the cell, ``start``, ``stop``, ``event``
        and the covariates of :data:`CONTACT_COVARIATES` (``weighted_neighbors``
        only with the intermediate counts) and ``extra_covariates``.
    """
    class_col, time_col = _event_columns(event)
    if neighborhood is None:
        count_col = weight_col = None
    else:
        neighborhood = neighborhood_name(neighborhood)
        count_col = f"inclusive_count_{neighborhood}"
        weight_col = f"intermediate_count_{neighborhood}"
    extra = list(dict.fromkeys(extra_covariates or []))
    for col in [c for c in ("TRACK_ID", "FRAME", count_col, time_col, *extra) if c]:
        if col not in reference.columns:
            raise KeyError(f"Column {col} not found in the reference table.")
    if lag < 0:
        raise ValueError("The lag must be positive.")
    scale = _time_scale(frame_to_min, duration_unit)

    keys = [c for c in ("well", "position") if c in reference.columns] + ["TRACK_ID"]
    per_cell = list(dict.fromkeys([time_col] + [c for c in (class_col, origin) if c and c in reference.columns]))
    # A count of the neighborhood of the model can also be an extra covariate.
    per_frame = list(dict.fromkeys(c for c in (count_col, weight_col, *extra) if c and c in reference.columns))
    data = (
        reference.dropna(subset=["TRACK_ID", "FRAME"])
        .loc[:, list(dict.fromkeys(keys + ["FRAME"] + per_cell + per_frame))]
        .assign(FRAME=lambda d: d["FRAME"].astype(int))
        .sort_values(keys + ["FRAME"])
        .drop_duplicates(keys + ["FRAME"])
    )
    contact = list(CONTACT_COVARIATES) if count_col else []
    columns = ["cell", *keys, "start", "stop", "event", *contact, *extra]
    if data.empty:
        return pd.DataFrame(columns=columns)

    # One row per cell and frame from its first to its last frame: frames
    # missing from a track count as without contact.
    cells = data.groupby(keys).agg(first=("FRAME", "min"), last=("FRAME", "max"),
                                   **{c: (c, "first") for c in per_cell})
    lengths = (cells["last"] - cells["first"] + 1).to_numpy()
    row_of_cell = np.repeat(np.arange(len(cells)), lengths)
    offsets = np.cumsum(lengths) - lengths
    grid = cells.index.to_frame(index=False).iloc[row_of_cell].reset_index(drop=True)
    grid["FRAME"] = np.repeat(cells["first"].to_numpy(), lengths) + np.arange(len(grid)) - offsets[row_of_cell]
    grid = grid.merge(data[keys + ["FRAME"] + per_frame], on=keys + ["FRAME"], how="left")

    covariates = {}
    if count_col:
        n = grid[count_col].fillna(0).to_numpy(dtype=float)
        touching = n > 0
        cumulative = pd.Series(touching).groupby(row_of_cell).cumsum().to_numpy()
        # Frames since the last frame out of contact, without reaching into
        # the previous cell.
        index = np.arange(len(grid))
        last_out = np.maximum.accumulate(np.where(touching, offsets[row_of_cell] - 1, index))
        ongoing = index - last_out
        covariates.update({
            "in_contact": touching.astype(int),
            "n_neighbors": n,
            "cumulative_contact": cumulative * scale,
            "ongoing_contact": ongoing * scale,
        })
    if weight_col and weight_col in grid.columns:
        covariates["weighted_neighbors"] = grid[weight_col].fillna(0).to_numpy(dtype=float)
    # A contact-site measurement is missing because there is no contact, a
    # count of neighbors (of another neighborhood, say) because the cell
    # was not detected, as for the contact covariates: 0. A cell
    # measurement is missing because the cell was not detected on that
    # frame: it keeps its last value; frames before its first measurement
    # stay missing and are left out of the fit.
    for col in extra:
        values = grid[col].astype(float)
        if col.startswith(("contact_", *COUNT_PREFIXES)):
            values = values.fillna(0)
        else:
            values = values.groupby(row_of_cell).ffill()
        covariates[col] = values.to_numpy()

    # When each cell is followed, and whether its event is seen.
    t_event = cells[time_col].to_numpy(dtype=float)
    happened = t_event >= 0
    kept = np.ones(len(cells), dtype=bool)
    if class_col in cells.columns:
        cls = cells[class_col].to_numpy(dtype=float)
        kept &= cls != 2  # the event happened before the cell was observed
        happened &= np.isnan(cls) | (cls == 0)
    start = cells["first"].to_numpy() + lag
    if origin is not None and origin in cells.columns:
        t_origin = cells[origin].to_numpy(dtype=float)
        later = t_origin >= 0
        start[later] = np.maximum(start[later], np.ceil(t_origin[later]).astype(int))
    last = cells["last"].to_numpy()
    with np.errstate(invalid="ignore"):
        end_event = np.ceil(np.where(happened, t_event, 0)).astype(int)
    happened &= end_event <= last + 1  # an event after the track is not seen
    end = np.where(happened, end_event, last)
    kept &= ~(happened & (t_event <= start))  # the event happened before the cell is followed

    # Intervals (t, t + 1] for start <= t < end, with the exposure at t - lag.
    frame = grid["FRAME"].to_numpy()
    rows = kept[row_of_cell] & (frame >= start[row_of_cell]) & (frame < end[row_of_cell])
    exposure = np.flatnonzero(rows) - lag
    table = grid.loc[rows, keys].reset_index(drop=True)
    labels = cells.index.to_frame(index=False).astype(str).agg("/".join, axis=1).to_numpy()
    table.insert(0, "cell", labels[row_of_cell[rows]])
    t = frame[rows]
    table["start"] = t * scale
    table["stop"] = (t + 1) * scale
    table["event"] = (happened[row_of_cell[rows]] & (t == end[row_of_cell[rows]] - 1)).astype(int)
    for name, values in covariates.items():
        table[name] = values[exposure]
    return table


def fit_hazard(
    table: pd.DataFrame,
    covariates: Sequence[str],
    strata: Optional[Sequence[str]] = None,
    penalizer: float = 0.0,
    standardize: bool = False,
):
    """
    Fit a Cox proportional-hazards model with time-varying covariates.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`time_varying_table`.
    covariates : sequence of str
        Covariates of the model. Those that do not vary are left out, with a
        warning.
    strata : sequence of str, optional
        Columns whose levels get their own baseline hazard, e.g. ``well`` to
        compare cells only with cells of the same well.
    penalizer : float, optional
        L2 penalty on the coefficients, 0.5 * penalizer * sum(coef ** 2)
        subtracted from the partial log-likelihood, whatever the number of
        cells and frames. A moderate one (0.5) barely moves a ratio supported by
        the data but keeps it finite when a covariate separates the cells with
        and without the event.
    standardize : bool, optional
        Divide each covariate that is not binary by its standard deviation,
        so that its hazard ratio is per standard deviation and comparable
        between covariates of different units (an area in px² and a
        duration in minutes, say).

    Returns
    -------
    fitter : lifelines.CoxTimeVaryingFitter
        The fitted model.
    summary : pandas.DataFrame
        One row per covariate: ``covariate``, ``coef``, ``hazard_ratio`` and
        its 95% interval ``ci_lower`` and ``ci_upper``, ``p``, ``scale`` (the
        step of the covariate a hazard ratio is per: its standard deviation
        when standardized, else 1), with ``n_cells`` and ``n_events``, and
        the ``effect`` read off the interval (see :func:`effect_of`).
    """
    from lifelines import CoxTimeVaryingFitter
    from lifelines.exceptions import ConvergenceWarning

    covariates = list(covariates)
    missing = [c for c in covariates if c not in table.columns]
    if missing:
        raise KeyError(f"Covariates {missing} are not in the table (weighted_neighbors needs the intermediate counts).")
    varying = [c for c in covariates if table[c].nunique(dropna=True) > 1]
    for c in set(covariates) - set(varying):
        logger.warning(f"Covariate {c} does not vary and is left out of the model.")
    if not varying:
        raise ValueError("No covariate varies: nothing to fit.")
    if table["event"].sum() == 0:
        raise ValueError("No event in the table: nothing to fit.")

    strata = list(strata or [])
    columns = ["cell", "start", "stop", "event", *varying, *strata]
    data = table[columns].dropna(subset=varying)
    if len(data) < len(table):
        logger.warning(f"{len(table) - len(data)} intervals without a value of the covariates are left out.")
    if data["event"].sum() == 0:
        raise ValueError("No event left once the intervals without a value are left out: nothing to fit.")
    constant = [c for c in varying if data[c].nunique() < 2]
    for c in constant:
        logger.warning(f"Covariate {c} does not vary once the intervals without a value are left out.")
    varying = [c for c in varying if c not in constant]
    if not varying:
        raise ValueError("No covariate varies: nothing to fit.")
    data = data.drop(columns=constant)
    scales = {}
    for c in varying:
        binary = data[c].isin((0, 1)).all()
        sd = data[c].std()
        scales[c] = sd if standardize and not binary and sd > 0 else 1.0
    data = data.assign(**{c: data[c] / scales[c] for c in varying})

    # lifelines multiplies the penalty by the number of rows, one per cell and
    # frame here: dividing it back makes the penalty independent of the length
    # of the movies, a weight on the partial log-likelihood of the events.
    fitter = CoxTimeVaryingFitter(penalizer=penalizer / len(data))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        fitter.fit(
            data,
            id_col="cell",
            event_col="event",
            start_col="start",
            stop_col="stop",
            strata=strata or None,
        )
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        logger.warning(
            "The hazard model converged poorly: a covariate may (almost) fully separate the cells "
            "with and without the event. A penalty keeps the hazard ratios finite."
        )
    s = fitter.summary
    summary = pd.DataFrame(
        {
            "covariate": s.index.to_numpy(),
            "coef": s["coef"].to_numpy(),
            "hazard_ratio": s["exp(coef)"].to_numpy(),
            "ci_lower": s["exp(coef) lower 95%"].to_numpy(),
            "ci_upper": s["exp(coef) upper 95%"].to_numpy(),
            "p": s["p"].to_numpy(),
            "scale": [scales[c] for c in s.index],
        }
    )
    summary["n_cells"] = data["cell"].nunique()
    summary["n_events"] = int(data["event"].sum())
    summary["effect"] = [effect_of(a, b) for a, b in summary[["ci_lower", "ci_upper"]].to_numpy(dtype=float)]
    return fitter, summary


def fit_hazard_per_neighborhood(
    reference: pd.DataFrame,
    neighborhoods: Sequence[str],
    event: str,
    covariates: Sequence[str],
    strata: Optional[Sequence[str]] = None,
    penalizer: float = 0.0,
    standardize: bool = False,
    split_by: Optional[str] = None,
    return_tables: bool = False,
    **table_options,
):
    """
    Fit the same hazard model for several neighborhoods, e.g. contact
    distances, to see whether the conclusion depends on the definition of a
    contact, and optionally once per condition of the wells.

    Parameters
    ----------
    reference : pandas.DataFrame
        Table of the reference population (see :func:`time_varying_table`).
    neighborhoods : sequence of str
        The neighborhoods to compare; empty to fit once without contact
        covariates, for a population without neighborhood (its row and long
        table are named ``none``).
    event, covariates, strata, penalizer, standardize
        As in :func:`time_varying_table` and :func:`fit_hazard`.
    split_by : str, optional
        A column of the reference table, e.g. ``concentrations``: the model
        is fitted once per value, to compare the hazard ratios between
        conditions; the rows of each fit get a ``condition`` column such as
        ``concentrations = 100``.
    return_tables : bool, optional
        Also return the long table of each neighborhood (of the first
        condition when split), to show or save it without building it again.
    **table_options
        Passed to :func:`time_varying_table` (``origin``, ``lag``, ...).

    Returns
    -------
    pandas.DataFrame
        The summaries of :func:`fit_hazard` stacked, with the
        ``neighborhood`` and its ``distance``; a neighborhood that cannot be
        fitted gets one row with its ``error``.
    dict of str to pandas.DataFrame
        With ``return_tables``: the long table of each neighborhood that could
        be built.
    """
    groups = _condition_groups(reference, split_by)
    summaries, tables = [], {}
    for condition, cells in groups:
        for neighborhood in list(neighborhoods) or [None]:
            neighborhood = None if neighborhood is None else neighborhood_name(neighborhood)
            name = neighborhood or "none"
            try:
                table = time_varying_table(cells, neighborhood, event, **table_options)
                tables.setdefault(name, table)
                _, summary = fit_hazard(
                    table, covariates, strata=strata, penalizer=penalizer, standardize=standardize
                )
            except Exception as e:
                logger.warning(f"Could not fit the hazard for {name}: {e}")
                summary = pd.DataFrame({"error": [str(e)]})
            summary.insert(0, "distance", np.nan if neighborhood is None else neighborhood_distance(neighborhood))
            summary.insert(0, "neighborhood", name)
            if split_by is not None:
                summary.insert(0, "condition", _condition_label(split_by, condition))
            summaries.append(summary)
    summary = pd.concat(summaries, ignore_index=True)
    return (summary, tables) if return_tables else summary


def fit_hazard_per_lag(
    reference: pd.DataFrame,
    neighborhoods: Sequence[str],
    event: str,
    covariates: Sequence[str],
    lags: Sequence[int],
    progress_callback: Optional[Callable[[int, int], None]] = None,
    **options,
) -> pd.DataFrame:
    """
    Fit the same hazard model at several lags between the exposure and the
    event: a lag scan.

    A lethal hit is not seen at once: a cell killed by a contact goes on
    looking alive for some frames before its death is seen. The hazard ratio
    of contact then rises over the lags that reach into the lethal contact
    and peaks at the delay between the hit and the death (see
    :func:`peak_lag`); a delay that varies from cell to cell gives a plateau
    over its range rather than a peak.

    Parameters
    ----------
    reference : pandas.DataFrame
        Table of the reference population (see :func:`time_varying_table`).
    neighborhoods, event, covariates
        As in :func:`fit_hazard_per_neighborhood`.
    lags : sequence of int
        The lags to fit, in frames, e.g. ``range(13)``.
    progress_callback : callable, optional
        Called with the number of lags done and their total.
    **options
        Passed to :func:`fit_hazard_per_neighborhood` (``strata``,
        ``penalizer``, ``split_by``...) and :func:`time_varying_table`
        (``origin``, ``duration_unit``...).

    Returns
    -------
    pandas.DataFrame
        The summaries of :func:`fit_hazard_per_neighborhood` stacked, with
        the ``lag`` of each fit first.
    """
    if "lag" in options or "return_tables" in options:
        raise TypeError("The lags are given by lags, and the long tables of a lag scan are not returned.")
    lags = [int(lag) for lag in lags]
    if not lags:
        raise ValueError("No lag to fit.")
    summaries = []
    for i, lag in enumerate(lags):
        summary = fit_hazard_per_neighborhood(reference, neighborhoods, event, covariates, lag=lag, **options)
        summary.insert(0, "lag", lag)
        summaries.append(summary)
        if progress_callback is not None:
            progress_callback(i + 1, len(lags))
    return pd.concat(summaries, ignore_index=True)


def peak_lag(scan: pd.DataFrame, covariate: str = "in_contact", significant: bool = False) -> pd.DataFrame:
    """
    The lag at which the hazard ratio of a covariate peaks, in a lag scan.

    Parameters
    ----------
    scan : pandas.DataFrame
        Output of :func:`fit_hazard_per_lag`.
    covariate : str
        The covariate whose peak is looked for.
    significant : bool, optional
        Keep only the peaks whose 95% interval is above 1: a peak of a ratio
        that is not clearly above 1 tells no delay.

    Returns
    -------
    pandas.DataFrame
        One row per neighborhood (and condition, when the scan was split):
        the row of the scan at the peak, its ``lag`` and ``hazard_ratio``
        among the others.
    """
    if "hazard_ratio" not in scan.columns:
        raise ValueError("No fit in the lag scan.")
    rows = scan[(scan["covariate"] == covariate) & scan["hazard_ratio"].notna()]
    if rows.empty:
        raise ValueError(f"No fit of {covariate} in the lag scan.")
    keys = [c for c in ("condition", "neighborhood") if c in rows.columns]
    peaks = rows.loc[rows.groupby(keys, sort=False)["hazard_ratio"].idxmax()]
    if significant:
        peaks = peaks[peaks["ci_lower"] > 1]
    return peaks.reset_index(drop=True)


def fit_delay_range(
    reference: pd.DataFrame,
    neighborhood: str,
    event: str,
    max_lag: int,
    covariate: str = "in_contact",
    strata: Optional[Sequence[str]] = None,
    penalizer: float = 0.0,
    split_by: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    **table_options,
) -> pd.DataFrame:
    """
    Fit the delay between a lethal contact and the event as a range of lags.

    When the delay varies from cell to cell, the lag scan of
    :func:`fit_hazard_per_lag` shows a plateau rather than a peak. Here the
    exposure of an interval is the contact averaged over the frames
    ``lo`` to ``hi`` before it (the fraction of them in contact, for
    ``in_contact``), as if each delay of the range were equally likely, and
    a Cox model is fitted for every range up to ``max_lag``. The ranges are
    compared by their log-likelihood (see :func:`delay_range`): every fit
    holds the same intervals, those followed from ``max_lag`` frames after
    the start of each cell, so that their likelihoods can be compared.

    Parameters
    ----------
    reference : pandas.DataFrame
        Table of the reference population (see :func:`time_varying_table`).
    neighborhood : str
        The neighborhood of the contacts.
    event : str
        The event, e.g. ``death``.
    max_lag : int
        The longest delay considered, in frames.
    covariate : str, optional
        The contact per frame that is averaged: ``in_contact`` (default),
        ``n_neighbors`` or ``weighted_neighbors``.
    strata, penalizer
        As in :func:`fit_hazard`.
    split_by : str, optional
        A column of the reference table: one surface per value.
    progress_callback : callable, optional
        Called with the number of fits done and their total.
    **table_options
        Passed to :func:`time_varying_table` (``origin``, ...).

    Returns
    -------
    pandas.DataFrame
        One row per range (and condition): ``lo``, ``hi``, the
        ``hazard_ratio`` of the averaged contact with its 95% interval, the
        ``log_likelihood`` of the fit (NaN when it failed), ``delta`` (its
        difference to the best range) and ``in_region``, whether the range is
        within the 95% likelihood region of the best one.
    """
    from scipy.stats import chi2

    if covariate not in PER_FRAME_CONTACT:
        raise ValueError(f"The covariate must be one of {PER_FRAME_CONTACT}.")
    if "lag" in table_options:
        raise TypeError("The lags are given by max_lag.")
    max_lag = int(max_lag)
    if max_lag < 0:
        raise ValueError("The lag must be positive.")
    strata = list(strata or [])
    # Two parameters, the ends of the range: the 95% region of the likelihood ratio.
    drop = chi2.ppf(0.95, 2) / 2
    groups = _condition_groups(reference, split_by)
    # The contact history reaches back before the origin the cells are followed from.
    history_options = {k: v for k, v in table_options.items() if k != "origin"}
    lags = list(range(max_lag + 1))
    n_fits = len(groups) * len(lags) * (len(lags) + 1) // 2
    done = 0
    surfaces = []
    for condition, cells in groups:
        table = time_varying_table(cells, neighborhood, event, lag=max_lag, **table_options)
        keys = ["cell", "start"]
        # The contact k frames before each interval: that of the same cell k rows above.
        full = time_varying_table(cells, neighborhood, event, lag=0, **history_options)
        contact = full.groupby("cell", sort=False)[covariate]
        lagged = pd.concat([full[keys], *[contact.shift(k).rename(k) for k in lags]], axis=1)
        history = (table[keys].merge(lagged, on=keys, how="left")[lags].to_numpy(dtype=float)
                   if len(table) else np.zeros((0, len(lags))))
        base = table[["cell", "start", "stop", "event", *strata]]
        rows = []
        for lo in range(max_lag + 1):
            for hi in range(lo, max_lag + 1):
                row = {"lo": lo, "hi": hi, "hazard_ratio": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
                       "p": np.nan, "log_likelihood": np.nan}
                try:
                    data = base.assign(exposure=history[:, lo:hi + 1].mean(axis=1))
                    fitter, summary = fit_hazard(data, ["exposure"], strata=strata, penalizer=penalizer)
                    row.update(summary.iloc[0][["hazard_ratio", "ci_lower", "ci_upper", "p"]].to_dict())
                    row["log_likelihood"] = float(fitter.log_likelihood_)
                except Exception as e:
                    logger.debug(f"No fit of the range [{lo}, {hi}]: {e}")
                rows.append(row)
                done += 1
                if progress_callback is not None:
                    progress_callback(done, n_fits)
        surface = pd.DataFrame(rows)
        surface["delta"] = surface["log_likelihood"] - surface["log_likelihood"].max()
        surface["in_region"] = surface["delta"] >= -drop
        surface["n_cells"] = table["cell"].nunique()
        surface["n_events"] = int(table["event"].sum())
        if split_by is not None:
            surface.insert(0, "condition", _condition_label(split_by, condition))
        surfaces.append(surface)
    return pd.concat(surfaces, ignore_index=True)


def delay_range(surface: pd.DataFrame) -> pd.DataFrame:
    """
    The best range of delays of :func:`fit_delay_range` (and of each
    condition), with the 95% interval of each of its ends: the extent of the
    likelihood region along that end.

    Returns
    -------
    pandas.DataFrame
        ``lo`` and ``hi`` with ``lo_ci_lower``, ``lo_ci_upper``,
        ``hi_ci_lower`` and ``hi_ci_upper``, and the fit of the best range
        (``hazard_ratio``, ``ci_lower``, ``ci_upper``, ``p``).
    """
    fitted = surface.dropna(subset=["log_likelihood"])
    if fitted.empty:
        raise ValueError("No range of delays could be fitted.")
    groups = fitted.groupby("condition", sort=False) if "condition" in fitted.columns else [(None, fitted)]
    rows = []
    for condition, group in groups:
        best = group.loc[group["log_likelihood"].idxmax()]
        region = group[group["in_region"]]
        row = {} if condition is None else {"condition": condition}
        row.update({
            "lo": int(best["lo"]), "lo_ci_lower": int(region["lo"].min()), "lo_ci_upper": int(region["lo"].max()),
            "hi": int(best["hi"]), "hi_ci_lower": int(region["hi"].min()), "hi_ci_upper": int(region["hi"].max()),
            **best[["hazard_ratio", "ci_lower", "ci_upper", "p"]].to_dict(),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def effect_of(ci_lower: float, ci_upper: float) -> str:
    """
    Read the effect of a covariate off its 95% interval: ``higher hazard``
    when it lies entirely above 1, ``lower hazard`` entirely below 1, ``no
    clear effect`` when it crosses 1 (or could not be computed).
    """
    if ci_lower > 1:
        return "higher hazard"
    if ci_upper < 1:
        return "lower hazard"
    return "no clear effect"


def _condition_groups(table: pd.DataFrame, split_by: Optional[str]) -> list:
    """``(value, rows)`` per value of ``split_by``; the whole table, under None, without it."""
    return [(None, table)] if split_by is None else list(table.groupby(split_by, sort=True))


def _condition_label(split_by: str, value) -> str:
    return f"{split_by} = {format_condition(value)}"


def format_condition(value) -> str:
    """A condition of a well as written in config.ini: 100 rather than 100.0."""
    return f"{value:g}" if isinstance(value, float) else str(value)


def condition_covariates(labels: Dict[str, Sequence]) -> Dict[str, Tuple[str, str, object]]:
    """
    The ways the conditions of the wells can enter a hazard model.

    Only the conditions that differ between wells are offered. A numeric one
    (a concentration) is a continuous covariate on its own scale
    (``concentrations``) or a log scale (``log10(1 + concentrations)``, the
    1 + keeping the wells at 0), or enters by level (``concentrations (each
    vs 0)``), which assumes no shape of the dose-response. A text one (an
    antibody) only by level, each value compared with that of the first well.

    Parameters
    ----------
    labels : dict
        The conditions of the wells, one value per well, as returned by
        :func:`~celldetective.utils.experiment.get_experiment_labels`.

    Returns
    -------
    dict
        Covariate names mapped to ``(kind, column, reference value)``, kind
        being ``linear``, ``log`` or ``levels``; the input of
        :func:`encode_conditions`.
    """
    options = {}
    for key, values in labels.items():
        if len(set(map(str, values))) < 2:
            continue
        numeric = all(isinstance(v, (int, float)) for v in values)
        if numeric:
            options[key] = ("linear", key, None)
            if min(values) >= 0:
                options[f"log10(1 + {key})"] = ("log", key, None)
        options[f"{key} (each vs {format_condition(values[0])})"] = ("levels", key, values[0])
    return options


def encode_conditions(
    reference: pd.DataFrame, covariates: Sequence[str], options: Dict[str, Tuple[str, str, object]]
) -> Tuple[pd.DataFrame, list]:
    """
    Give the conditions of the wells among the covariates their columns in
    the reference table: the value, or its log, for a continuous covariate;
    by level, one indicator per other value (``concentrations = 100`` is 1 in
    the wells at 100, 0 elsewhere, its hazard ratio comparing them with the
    wells of reference).

    Parameters
    ----------
    reference : pandas.DataFrame
        The reference table, with one column per condition (as loaded with
        :func:`~celldetective.utils.data_loaders.load_experiment_tables`).
    covariates : sequence of str
        The covariates of the model; those not in ``options`` are kept as
        they are.
    options : dict
        Output of :func:`condition_covariates`.

    Returns
    -------
    pandas.DataFrame
        The reference table with the new columns.
    list of str
        The covariates, each condition replaced by its columns.
    """
    columns, encoded = {}, []
    for covariate in covariates:
        if covariate not in options:
            encoded.append(covariate)
            continue
        kind, key, ref = options[covariate]
        if key not in reference.columns:
            raise KeyError(f"The table has no {key} column.")
        values = reference[key]
        if kind == "linear":
            columns[covariate] = values.astype(float)
        elif kind == "log":
            columns[covariate] = np.log10(1 + values.astype(float))
        else:
            levels = sorted(set(values.dropna()), key=lambda v: (str(type(v)), v))
            if levels and ref not in levels:
                # The wells of reference are not in the table (not selected):
                # one indicator per level would sum to 1 for every cell, the
                # baseline hazard, and could not be estimated.
                logger.warning(f"No cell with {key} = {format_condition(ref)}: the levels are compared with "
                               f"{format_condition(levels[0])} instead.")
                ref = levels[0]
            for value in (v for v in levels if v != ref):
                columns[f"{key} = {format_condition(value)}"] = (values == value).astype(int)
        encoded.extend(c for c in columns if c not in encoded)
    return reference.assign(**columns), encoded
