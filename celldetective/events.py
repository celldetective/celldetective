"""
Events Module
=============

This module handles the processing of time-to-event data and survival analysis.
It is designed to transform tracking data into formats suitable for survival analysis (e.g., Kaplan-Meier estimators) to study event dynamics like cell death or division.

Key Features
------------
-   **Data Transformation**: Converts raw tracking and event data into event/censorship indicators and survival times.
-   **Survival Analysis**: Wrappers for computing and fitting Kaplan-Meier survival curves.
-   **Censorship Handling**: robustly handles left and right censorship in time-series data.

Main Functions
--------------
-   `switch_to_events`: Core function to convert class and time data into survival analysis format (events vs. censored).
-   `compute_survival`: high-level function to compute survival statistics for a specific class of interest from a dataframe,
    against time or against a cumulated exposure (the time spent in contact, say).
-   `fit_cure_model`: the fraction of cells that never have the event, where a survival curve levels off.
-   `split_pairs_by_encounter`: the pairs split into encounters, one per contact episode, a population whose
    survival can be studied from the start of the contact; `encounter_endings` and `fit_contact_survival`: how long
    the contacts last and the cumulative incidence of each cause of their end (detachment, death of a cell).

Dependencies
------------
-   `lifelines`: Used for Kaplan-Meier fitting and survival analysis statistics.
"""

import warnings
from typing import List, Optional, Tuple, Sequence
import numpy as np
import pandas as pd
from collections import Counter

from lifelines import KaplanMeierFitter
from celldetective.utils.data_cleaning import collapse_pairs_by_episode, pair_keys

from celldetective.log_manager import get_logger
from celldetective.utils.event_status import first_observed_frames
from celldetective.utils.signal_windowing import EVENT

logger = get_logger(__name__)


def switch_to_events(
    classes: Sequence[int],
    event_times: Sequence[float],
    max_times: Sequence[float],
    origin_times: Optional[Sequence[float]] = None,
    left_censored: bool = True,
    FrameToMin: Optional[float] = None,
    cut_observation_time: Optional[float] = None,
    return_index: bool = False,
) -> Tuple[List[int], List[float]]:
    """
    Converts time-to-event data into a format suitable for survival analysis, optionally adjusting for left censorship
    and converting time units.

    This function processes event data by classifying each event based on whether it occurred or was censored by the end
    of the observation period. It calculates the survival time for each event, taking into account the possibility of left
    censorship and the option to convert time units (e.g., from frames to minutes).

    Parameters
    ----------
    classes : array_like
            An array indicating the class of each event (e.g., 0 for event, 1 for non-event, 2 for else).
    event_times : array_like
            An array of times at which events occurred. For non-events, this might represent the time of last observation.
    max_times : array_like
            An array of maximum observation times for each event.
    origin_times : array_like, optional
            An array of origin times for each event. If None, origin times are assumed to be zero, and `left_censored` is
            automatically set to False (default is None).
    left_censored : bool, optional
            Indicates whether to adjust for left censorship. If True, events with origin times are considered left-censored
            if the origin time is zero (default is True).
    FrameToMin : float, optional
            A conversion factor to transform survival times from frames (or any other unit) to minutes. If None, no conversion
            is applied (default is None).
    cut_observation_time : float or None, optional
            A cutoff time to artificially reduce the observation window and exclude late events. If None, uses all available data (default is None).
    return_index : bool, optional
            Also return the index, in the inputs, of each event or censorship kept (default is False).

    Returns
    -------
    tuple of lists
            A tuple containing two lists: `events` and `survival_times`. `events` is a list of binary indicators (1 for event
            occurrence, 0 for censorship), and `survival_times` is a list of survival times corresponding to each event or
            censorship.

    Notes
    -----
    - The function assumes that `classes`, `event_times`, `max_times`, and `origin_times` (if provided) are all arrays of
      the same length.
    - This function is particularly useful in preparing time-to-event data for survival analysis models, especially when
      dealing with censored data and needing to adjust time units.

    Examples
    --------
    >>> classes = [0, 1, 0]
    >>> event_times = [5, 10, 15]
    >>> max_times = [20, 20, 20]
    >>> origin_times = [0, 0, 5]
    >>> events, survival_times = switch_to_events(classes, event_times, max_times, origin_times, FrameToMin=0.5)
    # This would process the events considering left censorship and convert survival times to minutes.

    """

    events = []
    survival_times = []

    if origin_times is None:
        # then origin is zero
        origin_times = np.zeros_like(max_times)
        left_censored = False

    kept = []
    dropped = Counter()
    for i, (c, t, mt, ot) in enumerate(zip(classes, event_times, max_times, origin_times)):
        n_kept = len(events)
        # A time of 0 is a valid event time, and a survival time of 0 is kept.
        # Whether a change at the first observed frame was really observed is
        # decided upstream (Decision-0023), not here.
        is_event = c == EVENT and t >= 0

        if left_censored:

            if ot >= 0.0 and ot == ot:
                # origin time is larger than zero, no censorship
                if is_event:

                    delta_t = t - ot

                    # Special case: observation cut at arbitrary time
                    if cut_observation_time is not None:
                        if t >= cut_observation_time:
                            # event time larger than cut, becomes no event
                            delta_t = cut_observation_time - ot  # new time
                            if delta_t > 0:
                                events.append(0)
                                survival_times.append(delta_t)
                            else:
                                # negative delta t, invalid cell
                                pass
                        else:
                            # still event
                            if delta_t >= 0:
                                events.append(1)
                                survival_times.append(delta_t)
                            else:
                                # negative delta t, invalid cell
                                pass
                    else:
                        # standard mode
                        if delta_t >= 0:
                            events.append(1)
                            survival_times.append(delta_t)
                        else:
                            # negative delta t, invalid cell
                            pass
                elif c == 1:
                    delta_t = mt - ot
                    if cut_observation_time is not None:
                        # The cut shortens the observation, never extends it.
                        delta_t = min(mt, cut_observation_time) - ot
                    if delta_t > 0:
                        events.append(0)
                        survival_times.append(delta_t)
                    else:
                        # negative delta t, invalid cell
                        pass
                else:
                    pass
            else:
                # origin time is zero, the event is left censored (we did not observe it start)
                pass

        else:
            if is_event:
                if cut_observation_time is not None:
                    if t > cut_observation_time:
                        events.append(0)
                        survival_times.append(cut_observation_time - ot)
                    else:
                        events.append(1)
                        survival_times.append(t - ot)
                else:
                    events.append(1)
                    survival_times.append(t - ot)
            elif c == 1:
                events.append(0)
                if cut_observation_time is not None:
                    mt = min(mt, cut_observation_time)
                survival_times.append(mt - ot)
            else:
                pass

        if len(events) > n_kept:
            kept.append(i)
        else:
            dropped[str(c)] += 1

    if dropped:
        logger.info(
            "Survival leaves out %d cells (class: count): %s. Class 2 has no usable "
            "event time; other cells are left out when their origin is unknown "
            "(left-censored) or falls after their event or end of observation.",
            sum(dropped.values()),
            dict(dropped),
        )

    if FrameToMin is not None:
        survival_times = [s * FrameToMin for s in survival_times]
    if return_index:
        return events, survival_times, kept
    return events, survival_times


def compute_survival(
    df: pd.DataFrame,
    class_of_interest: str,
    t_event: str,
    t_reference: Optional[str] = None,
    FrameToMin: float = 1.0,
    cut_observation_time: Optional[float] = None,
    pairs: bool = False,
    exposure: Optional[str] = None,
    share: Optional[str] = None,
) -> Optional[KaplanMeierFitter]:
    """
    Computes survival analysis for a specific class of interest within a dataset, returning a fitted Kaplan-Meier
    survival curve based on event and reference times.

    Parameters
    ----------
    df : pandas.DataFrame
            The dataset containing tracking data, event times, and other relevant columns for survival analysis.
    class_of_interest : str
            The name of the column that specifies the class for which survival analysis is to be computed.
    t_event : str
            The column indicating the time of the event of interest (e.g., cell death or migration stop).
    t_reference : str or None, optional
            The reference column indicating the start or origin time for each track (e.g., detection time). If None,
            events are not left-censored (default is None).
    FrameToMin : float, optional
            Conversion factor to scale the frame time to minutes (default is 1, assuming no scaling).
    cut_observation_time : float or None, optional
            A cutoff time to artificially reduce the observation window and exclude late events. If None, uses all available data (default is None).
    pairs : bool, optional
            Whether the data represents pairs of cells. If True, grouping is done by 'REFERENCE_ID' and 'NEIGHBOR_ID',
            and 'ENCOUNTER_ID' for pairs split by encounter (see `split_pairs_by_encounter`). Default is False.
    exposure : str or None, optional
            A column of the table holding a non-negative quantity received at each frame, to use as the clock of the
            survival instead of time: the duration of a cell is then the sum of the column over its frames from its
            origin until its event (excluded) or the end of its observation, times ``FrameToMin``. With 1 at each
            frame in contact and 0 elsewhere, it is the time spent in contact; with the number of neighbors, the time
            in contact weighted by the number of neighbors; with a contact-site intensity, an integrated dose. Missing
            values count as 0. None (default) measures the survival against time.
    share : str or None, optional
            A column holding, for each unit with the event, the share of the event it is credited with, e.g.
            ``reference_share_death`` of encounters (see `split_pairs_by_encounter`): a target killed while in contact
            with two effectors credits each encounter with half of its death, an effector dividing while touching
            three targets each with a third of its division. The unit counts as having the event for
            that share and as censored at the same time for the rest, so that each event is counted once in all.
            None (default) credits each unit with the whole event.
    Returns
    -------
    ks : lifelines.KaplanMeierFitter or None
            A fitted Kaplan-Meier estimator object. If there are no events, returns None.

    Notes
    -----
    - The function groups the data by 'position' and 'TRACK_ID', extracting the minimum `class_of_interest` and `t_event`
      values for each track.
    - If `t_reference` is provided, the analysis assumes left-censoring and will use `t_reference` as the origin time for
      each track.
    - Without a reference (time 0 is the first frame of the movie), a cell whose first detection is not observed and
      which appears after that frame entered the field of view from the side, and is left out.
    - The function calls `switch_to_events` to determine the event occurrences and their associated survival times.
    - A Kaplan-Meier estimator (`KaplanMeierFitter`) is fitted to the data to compute the survival curve.

    Example
    -------
    >>> ks = compute_survival(df, class_of_interest="class_custom", t_event="time_custom", t_reference="t_firstdetection")
    >>> ks.plot_survival_function()

    """

    if t_reference == "0" or t_reference == 0:
        t_reference = None
    for kind, col in (("requested class", class_of_interest), ("event time", t_event), ("reference time", t_reference),
                      ("exposure column", exposure), ("share column", share)):
        if col is not None and col not in df.columns:
            raise KeyError(f"The {kind} {col} cannot be found in the dataframe...")

    if not pairs:
        groupby_cols = ["position", "TRACK_ID"]
    else:
        groupby_cols = ["position", "REFERENCE_ID", "NEIGHBOR_ID"]
        if "ENCOUNTER_ID" in df.columns:
            # Pairs split by encounter (see split_pairs_by_encounter).
            groupby_cols.append("ENCOUNTER_ID")

    grouped = df.groupby(groupby_cols)
    agg = {"cls": (class_of_interest, "min"), "t": (t_event, "min"), "last": ("FRAME", "max")}
    if t_reference is not None:
        agg["origin"] = (t_reference, "max")
    if share is not None:
        agg["share"] = (share, "first")
    units = grouped.agg(**agg)
    origin = units["origin"].to_numpy(dtype=float) if t_reference is not None else np.zeros(len(units))

    followed = np.ones(len(units), dtype=bool)
    if t_reference is None and not pairs and "class_firstdetection" in df.columns:
        # Time 0 is the first frame of the movie, and a cell entering the field of
        # view later, from the side, was not followed from it.
        from_the_side = (df["class_firstdetection"] != EVENT) & (
            first_observed_frames(df, groupby_cols) > 0
        )
        followed = ~from_the_side.groupby([df[c] for c in groupby_cols]).max().to_numpy()

    if t_reference is not None:
        # A reference event that was not observed gives no origin, even with a
        # time: a cell entering the field of view from the side keeps the time of
        # its first detection, but that is not when it arrived.
        reference_class = (
            "class" if t_reference == "t0" else t_reference.replace("t_", "class_", 1)
        )
        if reference_class in df.columns:
            observed = grouped[reference_class].min().to_numpy() == EVENT
            origin = np.where(observed, origin, -1.0)

    events, survival_times, kept = switch_to_events(
        units["cls"].to_numpy()[followed],
        units["t"].to_numpy()[followed],
        units["last"].to_numpy()[followed],
        origin_times=origin[followed],
        left_censored=t_reference is not None,
        cut_observation_time=cut_observation_time,
        return_index=True,
    )
    if len(events) == 0:
        return None
    events, durations = np.asarray(events), np.asarray(survival_times, dtype=float)
    kept = np.flatnonzero(followed)[kept]
    if exposure is not None:
        # The exposure received over the same frames, from the origin until
        # the event or the end of the observation (excluded).
        unit = grouped.ngroup().fillna(-1).to_numpy(dtype=int)  # -1: a row without its keys
        received = df[exposure].fillna(0).to_numpy(dtype=float)
        if (received < 0).any():
            raise ValueError(f"The exposure {exposure} must not be negative.")
        start, end = np.full(len(units), np.nan), np.full(len(units), np.nan)
        start[kept] = origin[kept]
        end[kept] = origin[kept] + durations
        frame = df["FRAME"].to_numpy(dtype=float)
        within = (unit >= 0) & (frame >= start[unit]) & (frame < end[unit])
        durations = np.bincount(unit[within], weights=received[within], minlength=len(units))[kept]
    durations = durations * FrameToMin
    if share is None:
        return KaplanMeierFitter().fit(durations, event_observed=events)

    shares = units["share"].to_numpy(dtype=float)[kept]
    shares = np.where(events == 1, np.nan_to_num(shares, nan=1.0), 1.0)
    split = shares < 1
    # The share of an event as the event, the rest as censored at the same time.
    observed = np.concatenate([events, np.zeros(split.sum(), dtype=int)])
    weights = np.concatenate([shares, 1 - shares[split]])
    with warnings.catch_warnings():
        # lifelines warns that its intervals assume whole weights.
        warnings.simplefilter("ignore")
        return KaplanMeierFitter().fit(np.concatenate([durations, durations[split]]), event_observed=observed,
                                       weights=weights)


def fit_cure_model(
    durations: Sequence[float],
    events: Sequence[int],
    n_boot: int = 200,
    seed: int = 0,
    weights: Optional[Sequence[float]] = None,
) -> pd.Series:
    """
    Fit a cure model to a survival: a fraction of the cells never has the
    event, the others have it at a constant rate.

    A cell is resistant with probability ``f``; otherwise its event happens
    at the rate ``rate`` per unit of the clock (time, or an exposure such as
    the time in contact, see `compute_survival`). The predicted survival
    ``f + (1 - f) * exp(-rate * x)`` levels off at ``f`` (see
    `cure_survival`). Against time, a plateau can also come from cells that
    are seldom exposed; against exposure, only from resistant cells. Events
    without exposure (a background death rate, say) are counted as caused
    by it.

    Parameters
    ----------
    durations, events : sequence
        The duration of each cell and whether it had the event (1) or was
        censored (0), e.g. ``km.durations`` and ``km.event_observed`` of the
        Kaplan-Meier estimator returned by `compute_survival`.
    n_boot : int, optional
        Resamples of the cells for the 95% intervals; 0 for none.
    seed : int, optional
        Seed of the resampling.
    weights : sequence, optional
        The weight of each duration, e.g. ``km.weights`` of an estimator
        whose events are shared (``compute_survival(..., share=...)``), where
        a cell credited with a share of its event appears twice; 1 for each
        by default.

    Returns
    -------
    pandas.Series
        ``resistant_fraction`` and ``rate`` with their 95% intervals
        (``*_ci_lower`` and ``*_ci_upper``, NaN without resampling),
        ``n_cells`` and ``n_events`` (weighted).
    """
    from scipy.optimize import minimize

    x = np.asarray(durations, dtype=float)
    d = np.asarray(events, dtype=int)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    if len(x) == 0 or (w * d).sum() == 0:
        raise ValueError("No event: nothing to fit.")
    # The rate is fitted on the clock divided by its mean, of order 1.
    scale = max(float(np.average(x, weights=w)), 1e-12)

    def fit(x, d, w, start=(0.2, 1.0)):
        def nll(theta):
            f, rate = theta
            decay = np.exp(-rate * x / scale)
            likelihood = np.where(d == 1, (1 - f) * rate / scale * decay, f + (1 - f) * decay)
            return -np.sum(w * np.log(np.clip(likelihood, 1e-300, None)))

        f, rate = minimize(nll, start, bounds=[(0, 0.999), (1e-6, 1e3)], method="L-BFGS-B").x
        return f, rate / scale

    f, rate = fit(x, d, w)
    ci = np.full((2, 2), np.nan)
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        draws = (rng.integers(0, len(x), len(x)) for _ in range(n_boot))
        # Each resample starts from the estimate, close to its own.
        boot = [fit(x[i], d[i], w[i], (f, rate * scale)) for i in draws if (w[i] * d[i]).sum() > 0]
        if boot:
            ci = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
    return pd.Series({
        "resistant_fraction": f,
        "resistant_fraction_ci_lower": ci[0, 0],
        "resistant_fraction_ci_upper": ci[1, 0],
        "rate": rate,
        "rate_ci_lower": ci[0, 1],
        "rate_ci_upper": ci[1, 1],
        "n_cells": len(x) if weights is None else float(w.sum()),
        "n_events": int(d.sum()) if weights is None else float((w * d).sum()),
    })


def cure_survival(x, resistant_fraction: float, rate: float) -> np.ndarray:
    """The survival predicted by `fit_cure_model` at ``x`` (time or exposure)."""
    return resistant_fraction + (1 - resistant_fraction) * np.exp(-rate * np.asarray(x, dtype=float))


def _cell_keys(df: pd.DataFrame, side: str) -> List[str]:
    """The columns telling the reference (or neighbor) cells of a pair table apart."""
    return pair_keys(df)[:-2] + [f"{side.upper()}_ID"]


def share_column(time_column: str) -> Optional[str]:
    """``reference_share_death`` for ``reference_t_death``: the share of an
    event of a cell credited to each of its encounters (see
    `split_pairs_by_encounter`); None for a column that is not the time of
    an event of a cell of the pairs, its first detection included."""
    if not time_column.startswith(("reference_t_", "neighbor_t_")) or time_column.endswith("_t_firstdetection"):
        return None
    side, event = time_column.split("_t_", 1)
    return f"{side}_share_{event}"


#: Appended to a cause for the part of a shared event credited to other encounters.
OTHERS_SHARE = " (others' share)"
#: The cause of the end of an encounter that is not seen to end.
CENSORED = "censored"
#: The cause of the end of an encounter without an event of either cell.
DETACHED = "detached"


def split_pairs_by_encounter(
    pairs: pd.DataFrame,
    neighborhood: str,
    window: int = 0,
    max_gap: int = 0,
) -> pd.DataFrame:
    """
    Split a pair table into encounters: each contact episode of a pair
    becomes a unit of its own, a population whose survival can be studied
    like that of cells.

    An encounter keeps the rows of its pair from its first to its last
    frame in contact, with ``ENCOUNTER_ID`` (its rank for the pair, from 1)
    and the times of its start and end, as events:

    -   ``t_encounter``: the first frame in contact, -1 when the pair is in
        contact from the first frame it is seen (its start is unknown);
    -   ``t_separation``: the first frame out of contact, with
        ``class_separation`` 0 when the separation is seen, 1 when the
        movie or a track cuts the encounter (censored).

    The events of the cells (``reference_t_death``, ``neighbor_t_...``,
    with their classes, as given by
    :func:`~celldetective.relative_measurements.expand_pair_table`) are
    restricted to the encounter: an event counts (class 0) when it happens
    during the encounter or within ``window`` frames after its end, as a
    death can be seen some frames after the lethal hit; an event before the
    encounter makes it class 2 (a dead cell cannot be killed), one after it
    class 1 (censored at its end). When an event belongs to several
    encounters of the cell (a target dying in contact with two effectors),
    ``<side>_share_<event>`` gives each its share, 1 / their number, to
    count the event once in all (see `compute_survival` and
    `encounter_endings`). The survival from ``t_encounter`` to
    ``t_separation`` is then that of the contacts, the one to
    ``reference_t_death`` that of the reference cells while in contact.

    Parameters
    ----------
    pairs : pandas.DataFrame
        The pair table, with the frames out of contact (without which no
        encounter is seen to end).
    neighborhood : str
        The neighborhood whose status defines the contacts.
    window : int, optional
        Frames after the end of an encounter in which an event of a cell
        still belongs to it.
    max_gap : int, optional
        Interruptions of the contact up to this many frames are bridged.

    Returns
    -------
    pandas.DataFrame
        The rows of the encounters.
    """
    keys = pair_keys(pairs)
    episodes = collapse_pairs_by_episode(pairs, neighborhood, max_gap=max_gap)
    # Without any contact, the table of the episodes is empty and untyped.
    bounds = episodes[keys + ["episode", "t_start", "t_end", "left_censored", "right_censored"]].astype(
        {k: pairs[k].dtype for k in keys}
    )
    # Each row with the last episode started by its frame, kept if not over.
    rows = pd.merge_asof(
        pairs.assign(FRAME=pairs["FRAME"].astype(float)).sort_values("FRAME"),
        bounds.assign(t_start=bounds["t_start"].astype(float)).sort_values("t_start"),
        left_on="FRAME", right_on="t_start", by=keys,
    )
    rows = rows[rows["FRAME"] <= rows["t_end"]].sort_values(keys + ["FRAME"]).reset_index(drop=True)
    rows["FRAME"] = rows["FRAME"].astype(pairs["FRAME"].dtype)

    start, end = rows["t_start"].to_numpy(dtype=float), rows["t_end"].to_numpy(dtype=float)
    rows["ENCOUNTER_ID"] = rows["episode"]
    rows["t_encounter"] = np.where(rows["left_censored"].astype(bool), -1.0, start)
    rows["t_separation"] = end + 1
    rows["class_separation"] = rows["right_censored"].astype(bool).astype(int)

    for col in [c for c in pairs.columns if share_column(c)]:
        side, event = col.split("_t_", 1)
        cls = f"{side}_class_{event}"
        t = rows[col].to_numpy(dtype=float)
        happened = t >= 0
        # An event before the observation (class 2) is before every encounter.
        before_observation = np.zeros(len(rows), dtype=bool)
        if cls in rows.columns:
            classes = rows[cls].to_numpy(dtype=float)
            happened &= classes == 0
            before_observation = classes == 2
        with np.errstate(invalid="ignore"):
            before = (happened & (t < start)) | before_observation
            during = happened & (t >= start) & (t <= end + 1 + window)
        rows[col] = np.where(during, t, -1.0)
        rows[cls] = np.select([during, before], [0, 2], 1)
        # The event shared between the encounters of the cell it belongs to.
        cell = _cell_keys(rows, side)
        n_credited = rows.loc[during, keys + ["episode"]].drop_duplicates().groupby(cell).size()
        cells = pd.MultiIndex.from_frame(rows[cell]) if len(cell) > 1 else pd.Index(rows[cell[0]])
        n = n_credited.reindex(cells).to_numpy(dtype=float)
        rows[share_column(col)] = np.where(during, 1 / n, np.nan)
    return rows.drop(columns=["episode", "t_start", "t_end", "left_censored", "right_censored"])


def encounter_endings(encounters: pd.DataFrame) -> pd.DataFrame:
    """
    How each encounter whose start is seen ends: one row per encounter, with
    its ``duration`` (frames in contact), ``ended`` (1 when its end is seen,
    0 when censored), ``cause``: ``reference <event>`` when an event of the
    reference cell belongs to it (see :func:`split_pairs_by_encounter`),
    else ``neighbor <event>``, else ``detached``, or ``censored``, and
    ``share``: the share of that event the encounter is credited with when
    the event belongs to several encounters of the cell (a target dying in
    contact with two effectors), 1 otherwise (see `split_shared_events`).

    Parameters
    ----------
    encounters : pandas.DataFrame
        Output of :func:`split_pairs_by_encounter`.

    Returns
    -------
    pandas.DataFrame
        One row per encounter.
    """
    keys = pair_keys(encounters) + ["ENCOUNTER_ID"]
    events = [c for c in encounters.columns if share_column(c)]
    shares = [share_column(c) for c in events if share_column(c) in encounters.columns]
    columns = ["well"] if "well" in encounters.columns else []
    columns += ["t_encounter", "t_separation", "class_separation", *events, *shares]
    first = encounters.groupby(keys, sort=False)[columns].first()
    first = first[first["t_encounter"] >= 0].reset_index()
    ended = first["class_separation"].to_numpy() == 0
    cause = np.where(ended, DETACHED, CENSORED).astype(object)
    share = np.ones(len(first))
    # The neighbor first, so that an event of the reference cell wins when both happen.
    for col in sorted(events, key=lambda c: (c.startswith("reference"), c)):
        side, event = col.split("_t_", 1)
        credited = ended & (first[col].to_numpy(dtype=float) >= 0)
        cause[credited] = f"{side} {event}"
        if share_column(col) in first.columns:
            share[credited] = first.loc[credited, share_column(col)].fillna(1).to_numpy(dtype=float)
    first["duration"] = first["t_separation"] - first["t_encounter"]
    first["ended"] = ended.astype(int)
    first["cause"] = cause
    first["share"] = share
    return first


def split_shared_events(endings: pd.DataFrame, split_shared: bool = True) -> pd.DataFrame:
    """
    The rows of :func:`encounter_endings` with a ``weight``. When an event
    belongs to several encounters (a target dying in contact with two
    effectors, an effector dying while touching two targets), it still ends
    each of them, but each is credited with its ``share`` of it only: the
    encounter gets two rows, its share with the cause ``<side> <event>`` and
    the rest with ``<side> <event> (others' share)``. The incidence of
    ``<side> <event>`` then counts each event once in all. Without
    ``split_shared``, each row has the weight 1.
    """
    rows = endings.assign(weight=1.0)
    if not split_shared:
        return rows
    shared = rows["share"].to_numpy(dtype=float) < 1
    others = rows[shared].assign(cause=lambda d: d["cause"] + OTHERS_SHARE, weight=lambda d: 1 - d["share"])
    rows.loc[shared, "weight"] = rows.loc[shared, "share"]
    return pd.concat([rows, others]).sort_index(kind="stable").reset_index(drop=True)


def _cumulative_incidences(
    durations: np.ndarray, causes: np.ndarray, weights: np.ndarray, names: Sequence[str], grid: np.ndarray
) -> np.ndarray:
    """The weighted Aalen-Johansen estimate of the cumulative incidence of
    each cause on a grid of times: at each time an end happens, the share of
    the contacts still going on that each cause ends, times the fraction
    still going on just before. ``causes`` holds the cause of each row, or
    the censored ones. Unlike lifelines' estimator, it takes weights and
    keeps the tied times."""
    times = np.unique(durations[causes != CENSORED])
    if len(times) == 0:  # no end seen, in a resample of a few contacts say
        return np.zeros((len(names), len(grid)))
    # The last of these times each row reaches (-1: none), at risk until then.
    last = np.searchsorted(times, durations, side="right") - 1
    reached = np.bincount(last + 1, weights=weights, minlength=len(times) + 1)
    at_risk = np.cumsum(reached[::-1])[::-1][1:]
    ending = {c: np.bincount(last[causes == c], weights=weights[causes == c], minlength=len(times)) for c in names}
    total = sum(ending.values()) if names else np.zeros(len(times))
    with np.errstate(invalid="ignore", divide="ignore"):
        hazard = np.where(at_risk > 0, total / at_risk, 0)
        before = np.concatenate([[1.0], np.cumprod(1 - hazard)[:-1]])
        steps = {c: np.cumsum(np.where(at_risk > 0, before * ending[c] / at_risk, 0)) for c in names}
    position = np.searchsorted(times, grid, side="right") - 1
    return np.array([np.where(position >= 0, steps[c][np.maximum(position, 0)], 0.0) for c in names])


def fit_contact_survival(
    endings: pd.DataFrame, FrameToMin: float = 1.0, n_boot: int = 200, seed: int = 0, split_shared: bool = False
):
    """
    The survival of the contacts, and the cumulative incidence of each cause
    of their end.

    Parameters
    ----------
    endings : pandas.DataFrame
        Output of :func:`encounter_endings`.
    FrameToMin : float, optional
        Duration of a frame in minutes.
    n_boot : int, optional
        Resamples for the 95% intervals of the incidences; 0 for none. The
        reference cells are resampled, with all their encounters, as the
        encounters of a cell are not independent.
    seed : int, optional
        Seed of the resampling.
    split_shared : bool, optional
        Credit an event shared between encounters to each by its share (see
        :func:`split_shared_events`).

    Returns
    -------
    lifelines.KaplanMeierFitter
        The fraction of contacts still going on after each duration, whatever
        ends them.
    dict of str to pandas.DataFrame
        For each cause, the fraction of contacts that it has ended by each
        duration, the other causes competing (``incidence``, with
        ``ci_lower`` and ``ci_upper``, NaN without resampling), indexed by
        the duration: at the longest durations the incidences of the causes
        and the survival sum to 1.
    """
    if endings.empty:
        raise ValueError("No contact episode with a seen start.")
    endings = split_shared_events(endings, split_shared)
    durations = endings["duration"].to_numpy(dtype=float) * FrameToMin
    causes = endings["cause"].to_numpy(dtype=object)
    weights = endings["weight"].to_numpy(dtype=float)
    with warnings.catch_warnings():
        # lifelines warns that its intervals assume whole weights.
        warnings.simplefilter("ignore")
        km = KaplanMeierFitter().fit(durations, event_observed=endings["ended"].to_numpy(), weights=weights,
                                     label="contacts going on")

    names = sorted(set(causes) - {CENSORED})
    grid = np.unique(np.concatenate([[0.0], durations]))
    estimate = _cumulative_incidences(durations, causes, weights, names, grid)
    bounds = np.full((2, len(names), len(grid)), np.nan)
    if n_boot > 0 and names:
        groups = list(endings.groupby(_cell_keys(endings, "reference"), sort=False).indices.values())
        rng = np.random.default_rng(seed)
        boot = []
        for _ in range(n_boot):
            rows = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
            boot.append(_cumulative_incidences(durations[rows], causes[rows], weights[rows], names, grid))
        bounds = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
    incidences = {
        c: pd.DataFrame({"incidence": estimate[k], "ci_lower": bounds[0, k], "ci_upper": bounds[1, k]},
                        index=pd.Index(grid, name="duration"))
        for k, c in enumerate(names)
    }
    return km, incidences
