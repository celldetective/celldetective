"""
Checks of the attraction tests against synthetic movies whose effectors are
drawn to the targets, blind to them, or drawn to them from a given frame on.
"""

import numpy as np
import pandas as pd
import pytest

from celldetective.attraction import (
    approach_bias,
    arrival_test,
    nearest_target_distances,
    pair_correlation,
    per_condition,
    population_distance,
    shift_tracks,
)
from celldetective.utils.synthetic_interactions import simulate_interactions

# Blind effectors dock to the targets they bump into, from 21 px between
# centres (target and effector radii plus the simulator's 3 px margin): the
# contact distance must reach that far.
SIZE = (320, 320)
CONTACT = 21
SMALL = dict(shape=SIZE, n_frames=60, n_targets=16, n_effectors=16, contact_durations=(4, 12), capture=True)


def tables(seeds=range(4), **kwargs):
    """Targets and effectors of several simulated positions."""
    targets, effectors = [], []
    for seed in seeds:
        sim = simulate_interactions(seed=seed, **{**SMALL, **kwargs})
        targets.append(sim.targets.assign(position=seed))
        effectors.append(sim.effectors.assign(position=seed))
    return pd.concat(targets, ignore_index=True), pd.concat(effectors, ignore_index=True)


@pytest.fixture(scope="module")
def attracted():
    return tables()


@pytest.fixture(scope="module")
def blind():
    return tables(attraction=0)


def test_blind_effectors_still_meet_targets(blind):
    # The trap the tests guard against: blind effectors make contacts too.
    _, effectors = blind
    assert (effectors["state"] == "docked").sum() > 100
    assert (effectors["state"] != "approach").all()


def test_attraction_zero_without_capture_never_docks():
    sim = simulate_interactions(seed=0, attraction=0)
    assert sim.episodes.empty


def test_attraction_out_of_range_is_refused():
    with pytest.raises(ValueError):
        simulate_interactions(attraction=1.5)


def test_arrival_test_finds_the_attraction(attracted):
    result = arrival_test(*attracted, CONTACT, shape=SIZE, n_shifts=99)
    pooled = result[result["position"] == "all"].iloc[0]
    assert pooled["ratio"] > 2
    assert pooled["p_value"] <= 0.02
    assert (result.loc[result["position"] != "all", "ratio"] > 1.5).all()


def test_arrival_test_clears_blind_effectors(blind):
    result = arrival_test(*blind, CONTACT, shape=SIZE, n_shifts=99)
    pooled = result[result["position"] == "all"].iloc[0]
    assert 0.8 < pooled["ratio"] < 1.25
    assert pooled["p_value"] > 0.05


def test_contact_distance_below_capture_range_inflates_blind_arrivals(blind):
    # Grazing passes end in a docking for real effectors and in nothing for
    # shifted ones: blind effectors look more attracted at 18 px than at 21.
    ratio = {d: arrival_test(*blind, d, shape=SIZE, n_shifts=49).iloc[-1]["ratio"] for d in (18, CONTACT)}
    assert ratio[18] > ratio[CONTACT]


def test_arrival_test_dates_a_recruitment_onset():
    attraction = np.r_[np.zeros(30), np.ones(30)]
    result = arrival_test(*tables(attraction=attraction), CONTACT, shape=SIZE, n_shifts=99, time_bins=[0, 30, 60])
    pooled = result[result["position"] == "all"].set_index("window_start")
    assert pooled.loc[0, "p_value"] > 0.05
    assert pooled.loc[30, "ratio"] > 2
    assert pooled.loc[30, "p_value"] <= 0.02


def test_arrival_test_columns_without_positions(attracted):
    targets, effectors = (df[df["position"] == 0].drop(columns="position") for df in attracted)
    result = arrival_test(targets, effectors, CONTACT, shape=SIZE, n_shifts=9)
    assert len(result) == 1
    assert {"arrivals", "free_steps", "rate", "null_rate", "ratio", "p_value"} <= set(result.columns)


def test_approach_bias_points_to_targets(attracted, blind):
    kwargs = dict(shape=SIZE, bins=[27, 39, 51], border=60, n_shifts=49)
    drawn = approach_bias(*attracted, CONTACT, **kwargs)
    assert (drawn["mean_cos"] > drawn["null_high"]).any()
    assert (drawn["mean_cos"] > 0).all()
    unbiased = approach_bias(*blind, CONTACT, **kwargs)
    assert (unbiased["mean_cos"] - unbiased["null_cos"]).abs().max() < 3 * unbiased["sem"].max()


def test_approach_bias_time_windows(attracted):
    bias = approach_bias(*attracted, CONTACT, shape=SIZE, bins=2, max_distance=45, n_shifts=0, time_bins=2)
    assert len(bias) == 4
    assert set(bias["window_start"]) == {0, 30}
    assert "null_cos" not in bias.columns


def test_shift_tracks_keeps_the_motion(attracted):
    _, effectors = attracted
    shifted = shift_tracks(effectors, SIZE, seed=0)
    original = effectors.sort_values(["position", "TRACK_ID", "FRAME"])
    keys = ["position", "TRACK_ID"]
    moved = shifted.groupby(keys)[["POSITION_X", "POSITION_Y"]].diff()
    raw = original.groupby(keys)[["POSITION_X", "POSITION_Y"]].diff()
    same = ~shifted["shift_seam"].to_numpy() & raw.notna().all(axis=1).to_numpy()
    np.testing.assert_allclose(moved.to_numpy()[same], raw.to_numpy()[same], atol=1e-6)
    assert shifted[["POSITION_X", "POSITION_Y"]].min().min() >= 0
    assert (shifted["POSITION_X"] < SIZE[1]).all() and (shifted["POSITION_Y"] < SIZE[0]).all()
    # One offset per position: the arrangement of the effectors is kept.
    xy = ["POSITION_X", "POSITION_Y"]
    for (_, before), (_, after) in zip(original.groupby("position"), shifted.groupby("position")):
        offset = np.mod(after[xy].to_numpy() - before[xy].to_numpy(), [SIZE[1], SIZE[0]])
        assert np.ptp(offset, axis=0).max() < 1e-4


def test_shift_tracks_of_stacked_tables(attracted):
    """The tables of several positions stacked repeat their index: each position still gets one offset."""
    _, effectors = attracted
    stacked = pd.concat([table.reset_index(drop=True) for _, table in effectors.groupby("position")])
    # Positions of different lengths, whose indices only partly overlap.
    stacked = pd.concat([stacked, stacked[stacked["FRAME"] < 10].assign(position="short").reset_index(drop=True)])
    shifted = shift_tracks(stacked, SIZE, seed=0)
    expected = shift_tracks(stacked.reset_index(drop=True), SIZE, seed=0)
    pd.testing.assert_frame_equal(shifted.reset_index(drop=True), expected.reset_index(drop=True))


def test_nearest_target_distances_place_attracted_effectors_closer(attracted, blind):
    near = nearest_target_distances(*attracted, shape=SIZE, bins=[CONTACT + 9], n_shifts=49).iloc[0]
    assert near["fraction"] > near["null_high"] and near["ratio"] > 1.4
    # Blind effectors are where chance puts them, beyond the size of the cells.
    far = nearest_target_distances(*blind, shape=SIZE, bins=[CONTACT + 9, 40], n_shifts=49)
    assert ((far["fraction"] >= far["null_low"] - 0.02) & (far["fraction"] <= far["null_high"] + 0.02)).all()
    # The fraction grows with the distance, up to all the effectors.
    curve = nearest_target_distances(*attracted, shape=SIZE, bins=5, max_distance=200, n_shifts=0)
    assert curve["fraction"].is_monotonic_increasing and curve["fraction"].iloc[-1] == 1
    assert "null" not in curve.columns


def test_pair_correlation_shows_how_far_effectors_gather(attracted, blind):
    rings = [0, CONTACT - 6, CONTACT + 9, 60, 90]
    gathered = pair_correlation(*attracted, shape=SIZE, bins=rings, n_shifts=49).set_index("low")
    assert gathered.loc[CONTACT - 6, "ratio"] > 1.5 * gathered.loc[CONTACT - 6, "ratio_high"]
    chance = pair_correlation(*blind, shape=SIZE, bins=rings, n_shifts=49).set_index("low")
    assert abs(chance.loc[60, "ratio"] - 1) < 0.2
    # Cells do not overlap: no pair closer than the sum of the radii.
    assert gathered.loc[0, "pairs"] == 0
    windows = pair_correlation(*attracted, shape=SIZE, bins=3, n_shifts=5, time_bins=2)
    assert len(windows) == 6 and {"window_start", "window_end"} <= set(windows.columns)
    with pytest.raises(ValueError):
        pair_correlation(*attracted, shape=SIZE, n_shifts=0)


def test_population_distance_has_every_window(attracted):
    last = int(attracted[1]["FRAME"].max())
    windows = population_distance(*attracted, shape=SIZE, n_shifts=2, time_bins=[0, last + 1, last + 5])
    assert list(windows["window_start"]) == [0, last + 1]
    assert np.isfinite(windows["distance"].iloc[0]) and np.isnan(windows["distance"].iloc[1])
    outside = population_distance(*attracted, shape=SIZE, n_shifts=2, time_bins=[last + 1, last + 5])
    assert len(outside) == 1 and outside["distance"].isna().all()


def test_population_distance_frame_by_frame(attracted):
    per_frame = population_distance(*attracted, shape=SIZE, n_shifts=5)
    assert list(per_frame["frame"]) == sorted(attracted[1]["FRAME"].unique())
    assert (per_frame["distance"] > 0).all() and (per_frame["null_low"] <= per_frame["null_high"]).all()
    windows = population_distance(*attracted, shape=SIZE, n_shifts=0, time_bins=3)
    assert len(windows) == 3 and "null" not in windows.columns


def test_per_condition_tells_the_conditions_apart(attracted, blind):
    # The same positions twice: attracted effectors in one condition, blind
    # ones in the other, each tested against its own shifted tracks.
    targets = pd.concat([attracted[0].assign(antibody="cognate"), blind[0].assign(antibody="blind")])
    effectors = pd.concat([attracted[1].assign(antibody="cognate"), blind[1].assign(antibody="blind")])
    result = per_condition(arrival_test, targets, effectors, "antibody", CONTACT, shape=SIZE, n_shifts=49)
    assert list(result.columns[:1]) == ["condition"]
    pooled = result[result["position"] == "all"].set_index("condition")["ratio"]
    assert pooled["cognate"] > 2
    assert 0.6 < pooled["blind"] < 1.5
    # Four positions per condition, the replicates of the comparison.
    assert (result[result["position"] != "all"].groupby("condition").size() == 4).all()

    curves = per_condition(pair_correlation, targets, effectors, "antibody", shape=SIZE, n_shifts=9,
                           max_distance=60, bins=6)
    assert curves.groupby("condition").size().to_dict() == {"blind": 6, "cognate": 6}


def test_per_condition_needs_the_column(attracted):
    with pytest.raises(KeyError):
        per_condition(arrival_test, *attracted, "antibody", CONTACT)


@pytest.mark.parametrize("split", [False, True], ids=["pooled", "per condition"])
def test_the_progress_reaches_the_end(attracted, split):
    targets, effectors = (table.assign(dose=table["position"]) for table in attracted)
    for test, args in ((arrival_test, (CONTACT,)), (approach_bias, (CONTACT,)), (nearest_target_distances, ()),
                       (pair_correlation, ()), (population_distance, ())):
        seen = []
        options = dict(shape=SIZE, n_shifts=2, progress_callback=lambda done, total: seen.append(done / total))
        if split:
            per_condition(test, targets, effectors, "dose", *args, **options)
        else:
            test(targets, effectors, *args, **options)
        assert seen == sorted(set(seen)) and seen[-1] == 1
