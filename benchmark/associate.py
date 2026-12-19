"""Are the extra picks real earthquakes? Associate picks across stations and count events.

A pick that matches no analyst pick is either a false pick or an arrival of an
earthquake the catalogue missed. One station cannot tell. Several stations can:
arrivals of a real earthquake are consistent with one origin time and place.

Picks from each input (the recording, a separated version, both together) are
associated with PyOcto. Three numbers are reported for each:

* events found, and how many coincide with a catalogued origin;
* events that coincide with none ("new");
* the same count after every station's picks are shifted in time by a different
  random amount. No real earthquake survives that, so this is the number of
  events the associator builds from chance alone.

    uv run --with pyocto --with obspy --with pandas python benchmark/associate.py PICKS.json CATALOGUE.xml STATIONS.txt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

AREA = dict(lat=(35.2, 36.4), lon=(-118.3, -116.9), zlim=(0.0, 25.0))


def read_stations(path: str) -> pd.DataFrame:
    """FDSN station text (``level=station&format=text``) to the table PyOcto expects."""
    table = pd.read_csv(path, sep="|")
    table.columns = [c.strip("# ").lower() for c in table.columns]
    return (
        pd.DataFrame(
            dict(
                id=table["station"],
                latitude=table["latitude"],
                longitude=table["longitude"],
                elevation=table["elevation"],
            )
        )
        .drop_duplicates("id")
        .reset_index(drop=True)
    )


def to_frame(picks: dict[str, list]) -> pd.DataFrame:
    rows = [(station, phase, float(t)) for station, items in picks.items() for phase, t, *_ in items]
    return pd.DataFrame(rows, columns=["station", "phase", "time"])


def union(a: dict[str, list], b: dict[str, list], tolerance: float = 0.5) -> dict[str, list]:
    """Picks of both inputs; one of two picks of the same phase closer than the tolerance is dropped."""
    out = {}
    for station in sorted(set(a) | set(b)):
        kept: list[tuple[str, float]] = []
        for phase, t, *_ in sorted([*a.get(station, []), *b.get(station, [])], key=lambda p: p[1]):
            if not any(ph == phase and abs(t - x) <= tolerance for ph, x in kept[-8:]):
                kept.append((phase, float(t)))
        out[station] = kept
    return out


def scramble(picks: dict[str, list], duration: float, rng: np.random.Generator) -> dict[str, list]:
    """Shift every station by its own random amount (30 s to half the record), wrapping around."""
    out = {}
    for station, items in picks.items():
        shift = rng.uniform(30.0, duration / 2) * rng.choice([-1, 1])
        out[station] = [(phase, (t + shift) % duration) for phase, t, *_ in items]
    return out


def associate(picks: dict[str, list], stations: pd.DataFrame, n_picks: int, n_each: int) -> pd.DataFrame:
    import pyocto

    model = pyocto.VelocityModel0D(p_velocity=6.0, s_velocity=3.46, tolerance=2.0)
    associator = pyocto.OctoAssociator.from_area(
        **AREA,
        velocity_model=model,
        time_before=300,
        n_picks=n_picks,
        n_p_picks=n_each,
        n_s_picks=n_each,
        n_p_and_s_picks=n_each,
        pick_match_tolerance=1.0,
        min_interevent_time=2.0,
    )
    frame = to_frame(picks)
    frame = frame[frame["station"].isin(stations["id"])]
    table = stations.copy()
    associator.transform_stations(table)
    events, _ = associator.associate(frame, table)
    return events


def count(events: pd.DataFrame, origins: np.ndarray, tolerance: float) -> dict:
    times = np.sort(events["time"].to_numpy()) if len(events) else np.array([])
    near = lambda t, pool: len(pool) > 0 and np.abs(pool - t).min() <= tolerance  # noqa: E731
    return dict(
        events=len(times),
        catalogued=int(sum(near(t, origins) for t in times)),
        new=int(sum(not near(t, origins) for t in times)),
        catalogue_found=int(sum(near(t, times) for t in origins)),
        times=[round(float(t), 2) for t in times],
    )


def run(
    picks: str,
    catalogue: str,
    stations_file: str,
    models: str = "tf,dprnn-deep",
    scrambles: int = 5,
    origin_tolerance: float = 3.0,
    levels: dict[str, tuple[int, int]] | None = None,
) -> dict:
    """Associate every input's picks at each strictness level; print and return the counts."""
    import obspy

    levels = levels or {"10 picks, 3 P and 3 S": (10, 3), "14 picks, 5 P and 5 S": (14, 5)}
    saved = json.loads(Path(picks).read_text())
    start, duration = obspy.UTCDateTime(saved["start"]), 60.0 * saved["minutes"]
    stations = read_stations(stations_file)
    events = obspy.read_events(catalogue)
    origins = np.array(sorted((e.preferred_origin() or e.origins[0]).time - start for e in events))
    origins = origins[(origins >= 0) & (origins < duration)]

    arms = {"analyst picks": saved["analyst"], "as recorded": saved["picks"]["as recorded"]}
    for name in models.split(","):
        arms[name] = saved["picks"][name]
        arms[f"as recorded + {name}"] = union(saved["picks"]["as recorded"], saved["picks"][name])

    result = dict(catalogue_events=len(origins), levels={})
    for label, (n_picks, n_each) in levels.items():
        rows = {}
        for name, arm in arms.items():
            row = count(associate(arm, stations, n_picks, n_each), origins, origin_tolerance)
            rng = np.random.default_rng(2026)
            chance = [len(associate(scramble(arm, duration, rng), stations, n_picks, n_each)) for _ in range(scrambles)]
            row["by_chance"] = dict(mean=float(np.mean(chance)), runs=chance)
            row["picks"] = int(sum(len(v) for v in arm.values()))
            rows[name] = row
            print(
                f"{label:22s} {name:26s} picks {row['picks']:5d}  events {row['events']:4d}  catalogued "
                f"{row['catalogued']:4d}  new {row['new']:4d}  catalogue found {row['catalogue_found']:4d}/"
                f"{len(origins)}  by chance {row['by_chance']['mean']:.1f} {chance}",
                flush=True,
            )
        result["levels"][label] = rows
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("picks")
    parser.add_argument("catalogue")
    parser.add_argument("stations")
    parser.add_argument("--models", default="tf,dprnn-deep")
    parser.add_argument("--scrambles", type=int, default=5)
    parser.add_argument("--origin-tolerance", type=float, default=3.0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    result = run(args.picks, args.catalogue, args.stations, args.models, args.scrambles, args.origin_tolerance)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
