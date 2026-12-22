"""
The long analyses of the Analysis tab, run in their own process so that the
interface stays responsive and the user can cancel them. They load the tables
themselves and return tables only: the windows plot them.
"""

import logging
from multiprocessing import Process, Queue
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

logger = logging.getLogger("celldetective")


class AnalysisProcess(Process):
    """
    Run one analysis and send its result to the progress window.

    ``process_args`` holds ``analysis``, a function of this module, and
    ``options``, its keyword arguments. The function also receives
    ``report(fraction, status=None)``, to call as it advances.
    """

    def __init__(self, queue: Optional[Queue] = None, process_args: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        self.queue = queue
        self.analysis = process_args["analysis"]
        self.options = process_args["options"]
        self.percent = None

    def run(self) -> None:
        try:
            result = self.analysis(report=self.report, **self.options)
        except Exception as e:
            logger.exception("The analysis failed.")
            self.queue.put({"status": "error", "message": str(e)})
        else:
            self.queue.put({"status": "finished", "result": result})

    def report(self, fraction: float, status: Optional[str] = None) -> None:
        """Send the progress, only when there is something new to show."""
        message = {}
        percent = int(100 * fraction)
        if percent != self.percent:
            self.percent = message["pos_progress"] = percent
        if status is not None:
            message["status"] = status
        if message:
            self.queue.put(message)

    def end_process(self) -> None:
        """Stop the analysis, finished or not."""
        if self.is_alive():
            self.terminate()


class _Stages:
    """The progress of an analysis made of stages, each a share of the whole
    given by its weight. Called with (done, total) within a stage."""

    def __init__(self, report: Callable, weights: Dict[str, float]) -> None:
        self.report = report
        self.weights = weights
        self.total = sum(weights.values())
        self.before = self.weight = 0.0

    def start(self, stage: str) -> None:
        self.before += self.weight
        self.weight = self.weights[stage]
        self.report(self.before / self.total, f"{stage.capitalize()}...")

    def __call__(self, done: int, total: int) -> None:
        self.report((self.before + self.weight * done / total) / self.total)


def _run_stages(stages: Dict[str, Tuple[float, Callable]], report: Callable) -> List[str]:
    """Run each stage, ``{name: (weight, function of the progress)}``, and
    return what went wrong: a stage that fails does not lose the others."""
    progress = _Stages(report, {name: weight for name, (weight, _) in stages.items()})
    errors = []
    for name, (_, run) in stages.items():
        progress.start(name)
        try:
            run(progress)
        except Exception as e:
            logger.exception(f"{name.capitalize()} failed.")
            errors.append(f"{name.capitalize()}: {e}")
    return errors


def _load(selection: Dict[str, Any], population: str) -> Optional[pd.DataFrame]:
    from celldetective.utils.data_loaders import load_experiment_tables

    return load_experiment_tables(population=population, **selection)


def spatial_analysis(
    selection: Dict[str, Any],
    reference: str,
    moving: str,
    tests: Sequence[str],
    contact_distance: float,
    max_distance: float,
    shape: Optional[Sequence[float]],
    n_shifts: int,
    time_bins: Optional[int],
    condition: Optional[str],
    report: Callable,
) -> Dict[str, Any]:
    """
    The tests of :mod:`celldetective.attraction` between two populations.

    Parameters
    ----------
    selection : dict
        The arguments of `load_experiment_tables` selecting the positions.
    reference, moving : str
        The populations.
    tests : sequence of str
        Among ``arrivals``, ``heading``, ``nearest distances``, ``pair
        correlation`` and ``population distance``.
    contact_distance, max_distance, shape, n_shifts, time_bins
        As in :mod:`celldetective.attraction`.
    condition : str, optional
        The column to run each test separately for.
    report : callable
        See :class:`AnalysisProcess`.

    Returns
    -------
    dict
        ``tables``, the result of each test that worked, and ``errors``.
    """
    from celldetective import attraction

    report(0, "Loading the tables...")
    targets, effectors = _load(selection, reference), _load(selection, moving)
    if targets is None or effectors is None:
        raise ValueError("No table could be loaded for the selection.")

    common = dict(shape=shape, n_shifts=n_shifts, time_bins=time_bins)
    far = dict(max_distance=max_distance, **common)
    calls = {
        "arrivals": (attraction.arrival_test, (contact_distance,), common),
        "heading": (attraction.approach_bias, (contact_distance,), far),
        "nearest distances": (attraction.nearest_target_distances, (), far),
        "pair correlation": (attraction.pair_correlation, (), far),
        "population distance": (attraction.population_distance, (), common),
    }
    tables = {}

    def stage(name):
        test, args, options = calls[name]

        def run(progress):
            if condition is None:
                tables[name] = test(targets, effectors, *args, progress_callback=progress, **options)
            else:
                tables[name] = attraction.per_condition(
                    test, targets, effectors, condition, *args, progress_callback=progress, **options
                )

        return run

    errors = _run_stages({name: (1, stage(name)) for name in tests}, report)
    return {"tables": tables, "errors": errors}


def hazard_analysis(
    selection: Dict[str, Any],
    population: str,
    neighborhoods: Sequence[str],
    event: str,
    covariates: Sequence[str],
    condition_options: Dict[str, tuple],
    options: Dict[str, Any],
    lag: int,
    query: str,
    max_scan_lag: int,
    delay_ranges: bool,
    long_table: bool,
    rates: Optional[Dict[str, Any]],
    episodes: Optional[Dict[str, Any]],
    report: Callable,
) -> Dict[str, Any]:
    """
    The analyses of the hazard window, with :mod:`celldetective.hazard`.

    Parameters
    ----------
    selection : dict
        The arguments of `load_experiment_tables` selecting the positions.
    population, neighborhoods, event, covariates
        The reference population and the model, as in
        `fit_hazard_per_neighborhood`.
    condition_options : dict
        Output of `condition_covariates`.
    options : dict
        The other arguments of `fit_hazard_per_neighborhood`, without the
        covariates of the long table.
    lag : int
        The lag of the model, in frames.
    query : str
        Selects rows of the reference table, all if empty.
    max_scan_lag : int
        Scan the lags up to this one; 0 for no scan.
    delay_ranges : bool
        Whether to fit the ranges of delays up to ``max_scan_lag``.
    long_table : bool
        Whether to return the long table of the first neighborhood.
    rates : dict, optional
        ``max_levels`` and ``query`` (on the intervals) of the event rates.
    episodes : dict, optional
        ``max_gap``, ``window``, ``align`` and ``bins`` of the contact
        episodes.
    report : callable
        See :class:`AnalysisProcess`.

    Returns
    -------
    dict
        ``errors`` and what was computed among ``summary``, ``scan``,
        ``surface`` and ``ranges`` (with the ``contact`` averaged),
        ``long``, ``rates``, ``outcomes`` and ``binned``.
    """
    from celldetective import hazard
    from celldetective.utils.data_cleaning import collapse_pairs_by_episode

    report(0, "Loading the tables...")
    reference = _load(selection, population)
    if reference is None:
        raise ValueError("No table could be loaded for the selection.")
    if query:
        reference = reference.query(query)
    reference, covariates = hazard.encode_conditions(reference, covariates, condition_options)
    options = {**options, "extra_covariates": [c for c in covariates if c not in hazard.CONTACT_COVARIATES]}
    split = options["split_by"]
    first = neighborhoods[0] if neighborhoods else None
    results, long_tables = {}, {}

    def fit(progress):
        results["summary"], tables = hazard.fit_hazard_per_neighborhood(
            reference, neighborhoods, event, covariates, lag=lag, return_tables=True, **options
        )
        # Only the long table of the first neighborhood is used.
        long_tables.update({k: v for k, v in tables.items() if k == (first or "none")})
        if long_table and long_tables:
            results["long"] = long_tables[first or "none"]

    def scan(progress):
        results["scan"] = hazard.fit_hazard_per_lag(
            reference, neighborhoods, event, covariates, range(max_scan_lag + 1), progress_callback=progress, **options
        )

    def ranges(progress):
        # The contact per frame of the model, in_contact unless another is checked.
        contact = next((c for c in covariates if c in hazard.PER_FRAME_CONTACT), "in_contact")
        table_options = {k: options[k] for k in ("origin", "frame_to_min", "duration_unit")}
        surface = hazard.fit_delay_range(
            reference, first, event, max_scan_lag, covariate=contact, strata=options["strata"],
            penalizer=options["penalizer"], split_by=split, progress_callback=progress, **table_options
        )
        results.update(ranges=hazard.delay_range(surface), surface=surface, contact=contact)

    def event_rates(progress):
        # Unsplit, the long table of the fit is the one of the rates.
        long = long_tables.get(first or "none") if split is None else None
        if long is None:
            table_options = {k: options[k] for k in ("origin", "frame_to_min", "duration_unit", "extra_covariates")}
            long = hazard.time_varying_table(reference, first, event, lag=lag, **table_options)
        if split is not None and split not in long.columns:
            # The conditions are those of the wells (unless also a covariate).
            long = long.merge(reference.groupby("well")[split].first(), left_on="well", right_index=True)
        if rates["query"]:
            long = long.query(rates["query"])
        results["rates"] = hazard.event_rates(long, covariates, max_levels=rates["max_levels"], split_by=split)

    def contact_episodes(progress):
        pairs = _load(selection, "pairs")
        if pairs is None or f"status_{first}" not in pairs.columns:
            raise ValueError(f"the pairs of {first} were not measured.")
        pairs = pairs[pairs["reference_population"] == population]
        collapsed = collapse_pairs_by_episode(pairs, first, max_gap=episodes["max_gap"])
        outcomes = hazard.episode_outcomes(
            collapsed, reference, event, window=episodes["window"], align=episodes["align"]
        )
        results.update(outcomes=outcomes, binned=hazard.binned_event_fraction(outcomes, episodes["bins"]))

    # The weight of a stage is its number of fits.
    n_fits = max(1, len(neighborhoods))
    stages = {"hazard model": (n_fits, fit)}
    if max_scan_lag > 0:
        stages["lag scan"] = (n_fits * (max_scan_lag + 1), scan)
        if delay_ranges and first is not None:
            stages["range of delays"] = ((max_scan_lag + 1) * (max_scan_lag + 2) / 2, ranges)
    if rates is not None:
        stages["event rates"] = (1, event_rates)
    if episodes is not None:
        stages["contact episodes"] = (1, contact_episodes)
    results["errors"] = _run_stages(stages, report)
    return results
