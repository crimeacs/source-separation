import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))

from overlap import RATIOS_DB, SPACINGS_S, align_components, build_mixtures, merge_picks, score  # noqa: E402


def _events(n=12, length=6000, seed=0):
    rng = np.random.default_rng(seed)
    events = rng.normal(0, 0.01, (n, 3, length))
    p = np.full(n, 900.0)
    s = p + rng.integers(200, 900, n)
    for i in range(n):
        events[i, :, int(p[i]) : int(p[i]) + 300] += rng.normal(0, 1, (3, 300))
    return events, p, s


def test_mixtures_place_arrivals_at_the_requested_spacing_and_level():
    events, p, s = _events()
    mixtures = build_mixtures(events, p, s, n_pairs=4)
    assert len(mixtures) == 4 * len(SPACINGS_S) * len(RATIOS_DB)
    for m in mixtures:
        assert m.data.shape == (3, 6000)
        assert np.isclose(m.arrivals[1, 0] - m.arrivals[0, 0], m.spacing_s * 100, atol=1)
        onset = int(m.arrivals[1, 0])
        assert np.abs(m.events[1][:, : onset - 5]).max() < 0.2 * np.abs(m.events[1]).max()  # B is quiet before its P
        level = 20 * np.log10(np.sqrt((m.events[1] ** 2).sum()) / np.sqrt((m.events[0] ** 2).sum()))
        assert abs(level - m.ratio_db) < 1.5  # the delayed event loses a little of its tail


def test_same_pairs_are_used_in_every_condition():
    events, p, s = _events()
    mixtures = build_mixtures(events, p, s, n_pairs=3)
    by_pair = {}
    for m in mixtures:
        by_pair.setdefault(m.pair, set()).add((m.spacing_s, m.ratio_db))
    assert all(len(v) == len(SPACINGS_S) * len(RATIOS_DB) for v in by_pair.values())


def test_align_components_undoes_a_swapped_component():
    rng = np.random.default_rng(1)
    early, late = np.zeros(3000), np.zeros(3000)
    early[300:900], late[1800:2600] = 1, 1
    estimates = np.stack([np.stack([early, late]) * rng.normal(size=(1, 3000)) for _ in range(3)])
    swapped = estimates.copy()
    swapped[2] = swapped[2][::-1]
    assert np.allclose(align_components(swapped), estimates)


def test_score_counts_hits_duplicates_and_false_picks():
    arrivals = np.array([[1000.0, 1500.0], [2000.0, np.nan]])
    picks = [("P", 1010.0), ("P", 1020.0), ("S", 1490.0), ("P", 2600.0), ("S", 2300.0)]
    found, n_picks, false = score(picks, arrivals, tolerance=50)
    assert found.tolist() == [[True, True], [False, False]]
    assert (n_picks, false) == (4, 2)  # the two close P picks count once
    assert merge_picks([("P", 1.0), ("S", 2.0), ("P", 3.0)], 5) == [("P", 1.0), ("S", 2.0)]
