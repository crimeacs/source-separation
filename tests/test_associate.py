import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmark"))

from associate import count, read_stations, scramble, to_frame, union  # noqa: E402


def test_union_keeps_one_of_two_close_picks_of_the_same_phase():
    a = {"X": [("P", 10.0), ("S", 14.0)]}
    b = {"X": [("P", 10.3), ("S", 15.0), ("P", 40.0)], "Y": [("P", 1.0)]}
    merged = union(a, b, tolerance=0.5)
    assert merged["X"] == [("P", 10.0), ("S", 14.0), ("S", 15.0), ("P", 40.0)]
    assert merged["Y"] == [("P", 1.0)]


def test_scramble_keeps_spacing_within_a_station_but_not_between_stations():
    picks = {"X": [("P", 100.0), ("S", 104.0)], "Y": [("P", 101.0), ("S", 106.0)]}
    moved = scramble(picks, duration=3600.0, rng=np.random.default_rng(0))
    for station in picks:
        times = [t for _, t in moved[station]]
        assert all(0 <= t < 3600 for t in times)
        assert np.isclose((times[1] - times[0]) % 3600, picks[station][1][1] - picks[station][0][1])
    assert not np.isclose(moved["X"][0][1] - moved["Y"][0][1], -1.0)


def test_count_separates_catalogued_from_new_events():
    import pandas as pd

    events = pd.DataFrame(dict(time=[10.0, 50.0, 200.0]))
    out = count(events, origins=np.array([11.0, 120.0]), tolerance=3.0)
    assert (out["events"], out["catalogued"], out["new"], out["catalogue_found"]) == (3, 1, 2, 1)
    assert count(pd.DataFrame(dict(time=[])), np.array([1.0]), 3.0)["events"] == 0


def test_tables(tmp_path):
    path = tmp_path / "stations.txt"
    path.write_text("#Network | Station | Latitude | Longitude | Elevation | SiteName\nCI|AAA|35.5|-117.3|670|x\n")
    stations = read_stations(str(path))
    assert list(stations.columns) == ["id", "latitude", "longitude", "elevation"]
    assert stations.iloc[0]["id"] == "AAA"
    assert to_frame({"AAA": [("P", 1.5, 2.0)]}).values.tolist() == [["AAA", "P", 1.5]]
