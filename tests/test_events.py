import unittest

import numpy as np
import pandas as pd
import pytest

from celldetective.events import compute_survival, cure_survival, fit_cure_model, switch_to_events

class TestEventSwitch(unittest.TestCase):

	@classmethod
	def setUpClass(self):
		self.classes = [0,0,1,1,2]
		self.event_times = [5.,8.5,-1,-1,-1]
		self.max_times = [10,10,10,10,10]
		self.origin_times = [0,3,2,1,0]

		self.expected_events = [1,1,0,0]
		self.expected_times = [5.,5.5,8,9]

	def test_expected_events(self):
		events, times = switch_to_events(
										self.classes,
										self.event_times,
										self.max_times,
										self.origin_times
										)
		self.assertEqual(events, self.expected_events)
		self.assertEqual(times, self.expected_times)


def exposure_table():
	# Cell 1 dies at frame 5 after 3 frames in contact; cell 2, never
	# touched, dies at frame 2; cell 3 survives 8 frames, 4 of them in
	# contact; cell 4 died before it was seen (class 2) and is left out.
	rows = []
	for track, cls, t, contact in (
		(1, 0, 5.0, [0, 1, 1, 0, 1, 1, 1, 1]),
		(2, 0, 2.0, [0] * 8),
		(3, 1, -1.0, [1, 1, 0, 0, 1, 1, 0, 0]),
		(4, 2, -1.0, [1] * 8),
	):
		for frame, c in enumerate(contact):
			rows.append({"position": "p", "TRACK_ID": track, "FRAME": frame, "class_death": cls,
						 "t_death": t, "in_contact": c, "t_firstdetection": 0.0})
	return pd.DataFrame(rows)


def test_survival_against_an_exposure():
	df = exposure_table()
	km = compute_survival(df, "class_death", "t_death", exposure="in_contact")
	# The contact before the event (frames 0 to 4), or before the last frame.
	assert list(km.durations) == [3, 0, 4]
	assert list(km.event_observed) == [1, 1, 0]
	# In minutes of contact, and with an origin.
	km = compute_survival(df, "class_death", "t_death", t_reference="t_firstdetection", FrameToMin=2.0,
						  exposure="in_contact")
	assert list(km.durations) == [6, 0, 8]
	# A cut makes the later deaths censored at the cut.
	km = compute_survival(df, "class_death", "t_death", exposure="in_contact", cut_observation_time=4)
	assert list(km.durations) == [2, 0, 2] and list(km.event_observed) == [0, 1, 0]
	# The same clock for pairs, here each cell with one neighbor.
	pairs = df.rename(columns={"TRACK_ID": "REFERENCE_ID"}).assign(NEIGHBOR_ID=0)
	km = compute_survival(pairs, "class_death", "t_death", exposure="in_contact", pairs=True)
	assert list(km.durations) == [3, 0, 4]
	with pytest.raises(KeyError):
		compute_survival(df, "class_death", "t_death", exposure="missing")
	with pytest.raises(ValueError):
		compute_survival(df.assign(in_contact=-1), "class_death", "t_death", exposure="in_contact")


def test_exposure_goes_to_the_right_cells_when_others_are_left_out():
	# Cell 1 enters from the side at frame 3; cell 3 has a first detection.
	rows = []
	for track, first, cls_first, t_first, contact, t_death in (
		(1, 3, 2, 2.5, 100, 6), (2, 0, 0, -1.0, 1, 4), (3, 2, 0, 1.5, 2, 6)):
		for frame in range(first, 8):
			rows.append(dict(position="p", TRACK_ID=track, FRAME=frame, class_death=0, t_death=t_death,
							 class_firstdetection=cls_first, t_firstdetection=t_first, in_contact=contact))
	df = pd.DataFrame(rows)

	km = compute_survival(df, "class_death", "t_death", exposure="in_contact")
	# From the start of the movie: cell 2 over frames 0-3, cell 3 over frames 2-5.
	assert sorted(km.durations) == [4, 8]

	km = compute_survival(df, "class_death", "t_death", t_reference="t_firstdetection", exposure="in_contact")
	# From the first detection: only cell 3 has one that was observed.
	assert list(km.durations) == [8]


def test_cure_model_recovers_the_resistant_fraction():
	rng = np.random.default_rng(0)
	n, f, rate = 600, 0.3, 0.2
	resistant = rng.random(n) < f
	t = np.where(resistant, np.inf, rng.exponential(1 / rate, n))
	followed = rng.uniform(10, 60, n)
	durations, events = np.minimum(t, followed), (t <= followed).astype(int)
	fit = fit_cure_model(durations, events, n_boot=50)
	assert abs(fit["resistant_fraction"] - f) < 0.05
	assert abs(fit["rate"] / rate - 1) < 0.15
	assert fit["resistant_fraction_ci_lower"] < fit["resistant_fraction"] < fit["resistant_fraction_ci_upper"]
	assert fit["rate_ci_lower"] < fit["rate"] < fit["rate_ci_upper"]
	assert fit["n_events"] == events.sum()
	assert cure_survival(0, 0.3, 0.2) == 1 and np.isclose(cure_survival(1e6, 0.3, 0.2), 0.3)
	with pytest.raises(ValueError):
		fit_cure_model(durations, np.zeros(n))


NB = "neighborhood_(targets-effectors)_contact_0_px"


def encounter_pairs(spec=None):
	# Each pair: its contacts (first, last frame), the death of its target
	# and of its effector (-1: none). Frames 0 to 20 are seen.
	spec = spec or {
		(1, 10): ([(2, 6)], 4.0, -1.0),    # the target dies during the contact
		(2, 11): ([(5, 9)], 11.0, -1.0),   # two frames after it ends
		(3, 12): ([(0, 4)], -1.0, -1.0),   # in contact from the first frame: start unknown
		(4, 13): ([(3, 20)], 10.0, -1.0),  # cut by the movie, the target dying during it
		(5, 14): ([(4, 8)], -1.0, 7.0),    # the effector dies during it
		(6, 15): ([(2, 3), (8, 9)], 9.0, -1.0),  # two encounters, the death in the second
		(7, 16): ([(3, 5)], 1.0, -1.0),    # the target was dead before
	}
	rows = []
	for (ref, neigh), (contacts, t_ref, t_neigh) in spec.items():
		for frame in range(21):
			rows.append({
				"position": "p", "well": "w", "reference_population": "targets",
				"neighbor_population": "effectors", "REFERENCE_ID": ref, "NEIGHBOR_ID": neigh, "FRAME": frame,
				f"status_{NB}": int(any(a <= frame <= b for a, b in contacts)),
				"reference_t_death": t_ref, "reference_class_death": 0 if t_ref >= 0 else 1,
				"neighbor_t_death": t_neigh, "neighbor_class_death": 0 if t_neigh >= 0 else 1,
			})
	return pd.DataFrame(rows)


def test_pairs_split_by_encounter():
	from celldetective.events import encounter_endings, fit_contact_survival, split_pairs_by_encounter

	encounters = split_pairs_by_encounter(encounter_pairs(), NB, window=1)
	per = encounters.groupby(["REFERENCE_ID", "ENCOUNTER_ID"]).first()
	assert per.loc[(3, 1), "t_encounter"] == -1
	assert list(per.loc[(6, 1), ["t_encounter", "t_separation", "class_separation"]]) == [2, 4, 0]
	assert per.loc[(4, 1), "class_separation"] == 1
	# The death belongs to the encounter it happens in (or within the window after).
	assert list(per["reference_class_death"]) == [0, 0, 1, 0, 1, 1, 0, 2]
	assert per.loc[(6, 2), "reference_t_death"] == 9 and per.loc[(6, 1), "reference_t_death"] == -1
	# Only the rows of the encounters are kept.
	assert len(encounters) == 5 + 5 + 5 + 18 + 5 + 2 + 2 + 3

	endings = encounter_endings(encounters)
	assert list(endings["REFERENCE_ID"]) == [1, 2, 4, 5, 6, 6, 7]
	assert list(endings["cause"]) == ["reference death", "reference death", "censored", "neighbor death",
									  "detached", "reference death", "detached"]
	assert list(endings["duration"]) == [5, 5, 18, 5, 2, 2, 3]
	km, incidences = fit_contact_survival(endings)
	total = km.survival_function_.iloc[-1, 0] + sum(f["incidence"].iloc[-1] for f in incidences.values())
	assert np.isclose(total, 1)

	# Without the window, the death seen after the contact is not part of it.
	endings0 = encounter_endings(split_pairs_by_encounter(encounter_pairs(), NB, window=0))
	assert endings0.loc[endings0["REFERENCE_ID"] == 2, "cause"].item() == "detached"

	# The encounters are a population for compute_survival: how long contacts last...
	km = compute_survival(encounters, "class_separation", "t_separation", t_reference="t_encounter", pairs=True)
	assert sorted(km.durations) == sorted([5, 5, 17, 5, 2, 2, 3])
	assert km.event_observed.sum() == 6
	# ... and how long a target survives in contact, censored when the contact ends.
	km = compute_survival(encounters, "reference_class_death", "reference_t_death", t_reference="t_encounter",
						  pairs=True)
	assert sorted(zip(km.durations, km.event_observed)) == sorted(
		[(2, 1), (6, 1), (7, 1), (4, 0), (1, 0), (1, 1)])



def test_the_first_detection_of_a_cell_is_no_event():
	from celldetective.events import encounter_endings, split_pairs_by_encounter

	pairs = encounter_pairs({(1, 10): ([(2, 6)], -1.0, -1.0), (2, 11): ([(2, 6)], 4.0, -1.0)})
	# The cells are first seen at the start of their contact.
	pairs = pairs.assign(reference_t_firstdetection=2.0, reference_class_firstdetection=0)
	encounters = split_pairs_by_encounter(pairs, NB)
	assert (encounters["reference_t_firstdetection"] == 2).all()
	assert "reference_share_firstdetection" not in encounters.columns
	assert list(encounter_endings(encounters)["cause"]) == ["detached", "reference death"]


def test_encounters_without_any_contact():
	from celldetective.events import encounter_endings, split_pairs_by_encounter

	encounters = split_pairs_by_encounter(encounter_pairs({(1, 10): ([], 4.0, -1.0)}), NB)
	assert encounters.empty and "t_separation" in encounters.columns
	assert encounter_endings(encounters).empty


def test_shares_without_positions_or_populations():
	from celldetective.events import split_pairs_by_encounter

	pairs = encounter_pairs({(1, 10): ([(2, 6)], 4.0, -1.0), (1, 11): ([(3, 6)], 4.0, -1.0)})
	pairs = pairs.drop(columns=["position", "reference_population", "neighbor_population"])
	encounters = split_pairs_by_encounter(pairs, NB)
	assert (encounters["reference_share_death"] == 0.5).all()


def test_contact_survival_with_a_resample_without_any_end():
	from celldetective.events import encounter_endings, fit_contact_survival, split_pairs_by_encounter

	# Most resamples of the targets hold no end of a contact.
	spec = {(i, 100 + i): ([(2, 20)], -1.0, -1.0) for i in range(1, 8)}
	spec[(8, 108)] = ([(2, 5)], -1.0, -1.0)
	km, incidences = fit_contact_survival(encounter_endings(split_pairs_by_encounter(encounter_pairs(spec), NB)))
	assert list(incidences) == ["detached"]
	assert np.isclose(incidences["detached"]["incidence"].iloc[-1], 1 / 8)
	assert incidences["detached"]["ci_lower"].iloc[-1] == 0


def test_a_death_shared_between_encounters_counts_once():
	from celldetective.events import (encounter_endings, fit_contact_survival, split_pairs_by_encounter,
									  split_shared_events)

	# Target 1 dies at frame 6 in contact with effectors 10 and 11; target 2
	# dies at frame 8 with effector 12 alone; target 3 survives its contact.
	spec = {
		(1, 10): ([(2, 7)], 6.0, -1.0),
		(1, 11): ([(4, 7)], 6.0, -1.0),
		(2, 12): ([(3, 9)], 8.0, -1.0),
		(3, 13): ([(2, 6)], -1.0, -1.0),
	}
	encounters = split_pairs_by_encounter(encounter_pairs(spec), NB)
	per = encounters.groupby("NEIGHBOR_ID").first()
	assert list(per["reference_share_death"].fillna(0)) == [0.5, 0.5, 1, 0]

	args = ("reference_class_death", "reference_t_death")
	whole = compute_survival(encounters, *args, t_reference="t_encounter", pairs=True)
	split = compute_survival(encounters, *args, t_reference="t_encounter", pairs=True,
							 share="reference_share_death")
	assert whole.event_observed.sum() == 3
	# Two deaths in all; the durations are the same, the halves censored.
	assert np.isclose((split.weights * split.event_observed).sum(), 2)
	assert np.isclose(split.weights.sum(), 4)
	# After 2 frames, half a death out of 4 encounters instead of a whole one.
	assert np.isclose(whole.predict(2), 0.75) and np.isclose(split.predict(2), 0.875)

	endings = encounter_endings(encounters)
	assert list(endings["share"]) == [0.5, 0.5, 1, 1]
	endings = split_shared_events(endings)
	death = endings[endings["cause"] == "reference death"]
	assert np.isclose(death["weight"].sum(), 2)
	assert np.isclose(endings.loc[endings["cause"] == "reference death (others' share)", "weight"].sum(), 1)
	# Each shared encounter still ends with the death, in two rows of weight 1/2.
	assert np.isclose(endings["weight"].sum(), 4)
	km, incidences = fit_contact_survival(encounter_endings(encounters), n_boot=20, split_shared=True)
	total = km.survival_function_.iloc[-1, 0] + sum(f["incidence"].iloc[-1] for f in incidences.values())
	assert np.isclose(total, 1)
	assert (incidences["reference death"]["ci_lower"] <= incidences["reference death"]["incidence"] + 1e-12).all()


def test_an_event_of_the_neighbor_shared_between_encounters_counts_once():
	from celldetective.events import encounter_endings, split_pairs_by_encounter, split_shared_events

	# Effector 10 dies at frame 6 while touching targets 1 and 2; effector 11
	# dies at frame 8 with target 3 alone; effector 12 survives.
	spec = {
		(1, 10): ([(2, 7)], -1.0, 6.0),
		(2, 10): ([(4, 7)], -1.0, 6.0),
		(3, 11): ([(3, 9)], -1.0, 8.0),
		(4, 12): ([(2, 6)], -1.0, -1.0),
	}
	encounters = split_pairs_by_encounter(encounter_pairs(spec), NB)
	per = encounters.groupby("REFERENCE_ID").first()
	assert list(per["neighbor_share_death"].fillna(0)) == [0.5, 0.5, 1, 0]
	assert per["reference_share_death"].isna().all()

	args = ("neighbor_class_death", "neighbor_t_death")
	split = compute_survival(encounters, *args, t_reference="t_encounter", pairs=True,
							 share="neighbor_share_death")
	assert np.isclose((split.weights * split.event_observed).sum(), 2)

	endings = split_shared_events(encounter_endings(encounters))
	assert np.isclose(endings.loc[endings["cause"] == "neighbor death", "weight"].sum(), 2)
	assert np.isclose(endings.loc[endings["cause"] == "neighbor death (others' share)", "weight"].sum(), 1)


if __name__=="__main__":
	unittest.main()