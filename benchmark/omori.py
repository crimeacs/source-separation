"""Is the delay before aftershock decay real? Omori-Utsu fits with a measured detection function.

Input is the output of ``modal_app.py::early``: for every station and mainshock, the picks on the record
as it is and after separation, the background level every 5 s, and known added earthquakes with whether
each was found. Amplitudes are peaks of the 3 s after an arrival, in a broad (1-45 Hz) and a high
(10-45 Hz) band, measured the same way for real and added events.

The analysis was fixed before the fits were run:

* An event is a P pick at one station. Its size is the station magnitude from that station's
  amplitude-magnitude line (fitted on catalogued events of the first hour after the M6.4).
* Time runs from the arrival of the mainshock at the station, up to 12 hours.
* ``raw`` fit: every P pick at or above the size cutoff from 10 s on, no correction. This is what a study
  does when it trusts its catalogue.
* ``corrected`` fit: only the 5 s bins in which an event of the cutoff size stands at least ``SNR_FLOOR``
  times above the background of the bin before (an exposure mask: blind periods are left out of the
  likelihood instead of being counted as quiet), and each pick weighted by one over its measured
  detection probability.
* Rate model: K (t + c)^-p per station, with c and p shared by all stations.
* The interval on c is a profile-likelihood interval, widened for unequal weights.
* Reading the result:
  - artefact: raw c shrinks as the cutoff rises and as the detector improves, while the corrected
    interval includes zero and its upper limit lies below the raw estimate;
  - physical: corrected c excludes zero, is stable across cutoffs and bands, and agrees between detectors.
  Anything else is reported as unresolved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

ARMS = ("as recorded", "separated")
BANDS = {"broad": 1, "high": 2}  # column of the amplitude in a pick or a calibration row
SNR_FLOOR = 5.0
HORIZON = 12 * 3600.0
RAW_START = 10.0
C_GRID = 10 ** np.linspace(-1, 5, 61)
WINDOWS = ((-1e9, 1800.0), (1800.0, 7200.0), (7200.0, 1e9))


def load(folder: str) -> dict:
    """Every station of one mainshock, with times counted from the mainshock's arrival there."""
    out = {}
    for path in sorted(Path(folder).glob("*.json")):
        raw = json.loads(path.read_text())
        grid = raw["grid_s"]
        level = {band: np.maximum(np.array(v), 1e-6) for band, v in raw["background"].items()}
        first = int(raw["origin_s"] / grid) - 1
        quiet = np.median(level["broad"][:first])
        onset = (first + int(np.argmax(level["broad"][first:] > 10 * quiet))) * grid
        added = [a for a in raw["added"] if not a["occupied"]]
        out[raw["station"]] = dict(
            grid=grid,
            onset=onset,
            level=level,
            picks={arm: np.array([p[1:] for p in raw["picks"][arm] if p[0] == "P"]).reshape(-1, 3) for arm in ARMS},
            added_t=np.array([a["t"] for a in added]),
            added={band: np.array([a[band] for a in added]) for band in BANDS},
            found={arm: np.array([a["found"][arm][0] for a in added]) for arm in ARMS},
            calibration=np.array(raw["calibration"]).reshape(-1, 4),
        )
    return out


def level_before(station: dict, band: str, t: np.ndarray) -> np.ndarray:
    """Background of the 5 s bin before the one that holds each time."""
    level = station["level"][band]
    return level[np.clip((np.asarray(t) / station["grid"]).astype(int) - 1, 0, len(level) - 1)]


def magnitude_lines(stations: dict, band: str) -> dict:
    """Robust line log10(amplitude) = slope * magnitude + intercept for every station."""
    lines = {}
    for name, s in stations.items():
        m, a = s["calibration"][:, 0], np.log10(s["calibration"][:, BANDS[band]] + 1e-9)
        keep = np.ones(len(m), dtype=bool)
        for _ in range(3):
            line = np.polyfit(m[keep], a[keep], 1)
            residual = a - np.polyval(line, m)
            keep = np.abs(residual) < 1.5 * residual[keep].std()
        lines[name] = line
    return lines


def detection_data(stations: dict, arm: str, band: str, window: tuple[float, float] = (-1e9, 1e9)):
    x, y = [], []
    for s in stations.values():
        since = s["added_t"] - s["onset"]
        keep = (since >= window[0]) & (since < window[1])
        x.append(np.log10(s["added"][band][keep] / level_before(s, band, s["added_t"][keep])))
        y.append(s["found"][arm][keep])
    return np.concatenate(x), np.concatenate(y).astype(float)


def fit_detection(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Logistic model with a ceiling: P detection against log10(amplitude / background)."""

    def loss(beta):
        p = np.clip(detection(beta, x), 1e-9, 1 - 1e-9)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum()

    return minimize(loss, [-3.0, 3.0, 3.0], method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-4)).x


def detection(beta: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (1 / (1 + np.exp(-beta[2]))) / (1 + np.exp(-np.clip(beta[0] + beta[1] * x, -30, 30)))


def integral(lo: np.ndarray, hi: np.ndarray, c: float, p: float) -> np.ndarray:
    """Integral of (t + c)^-p over each [lo, hi]."""
    if abs(p - 1) < 1e-6:
        return np.log((hi + c) / (lo + c))
    return ((hi + c) ** (1 - p) - (lo + c) ** (1 - p)) / (1 - p)


def log_likelihood(groups: list[dict], c: float, p: float) -> float:
    """Weighted Omori-Utsu log-likelihood with the productivity of every group profiled out."""
    total = 0.0
    for g in groups:
        exposure, weight = integral(g["lo"], g["hi"], c, p).sum(), g["w"].sum()
        total += weight * np.log(weight / exposure) - p * (g["w"] * np.log(g["t"] + c)).sum() - weight
    return total


def fit_omori(groups: list[dict]) -> dict:
    """Best c and p, and the 95% profile interval on c (None where the data set no limit)."""
    profile, slopes = [], []
    for c in C_GRID:
        best = minimize_scalar(lambda p, c=c: -log_likelihood(groups, c, p), bounds=(0.2, 3.0), method="bounded")
        profile.append(-best.fun)
        slopes.append(best.x)
    profile = np.array(profile)
    weights = np.concatenate([g["w"] for g in groups])
    inside = 2 * (profile.max() - profile) / ((weights**2).sum() / weights.sum()) <= 3.84
    top = int(np.argmax(profile))
    return dict(
        c=float(C_GRID[top]),
        p=float(slopes[top]),
        c_low=None if inside[0] else float(C_GRID[inside][0]),
        c_high=None if inside[-1] else float(C_GRID[inside][-1]),
        events=int(len(weights)),
        largest_weight=float(weights.max()),
    )


def groups_for(stations: dict, lines: dict, beta, arm: str, band: str, cutoff: float, corrected: bool):
    groups, starts = [], []
    for name, s in stations.items():
        slope, intercept = lines[name]
        amplitude_cut = 10 ** (slope * cutoff + intercept)
        picks = s["picks"][arm]
        t, a = picks[:, 0] - s["onset"], picks[:, BANDS[band]]
        if corrected:
            edges = np.arange(len(s["level"][band]) + 1) * s["grid"] - s["onset"]
            lo, hi = np.clip(edges[:-1], RAW_START, HORIZON), np.clip(edges[1:], RAW_START, HORIZON)
            previous = np.concatenate([s["level"][band][:1], s["level"][band][:-1]])
            visible = (amplitude_cut >= SNR_FLOOR * previous) & (hi > lo)
            index = np.clip((picks[:, 0] / s["grid"]).astype(int), 0, len(visible) - 1)
            keep = visible[index] & (a >= amplitude_cut) & (t >= RAW_START) & (t < HORIZON)
            x = np.log10(a[keep] / level_before(s, band, picks[keep, 0]))
            weight = 1 / np.clip(beta(x, t[keep]), 0.05, 1)
            lo, hi = lo[visible], hi[visible]
        else:
            lo, hi = np.array([RAW_START]), np.array([HORIZON])
            keep = (t >= RAW_START) & (t < HORIZON) & (a >= amplitude_cut)
            weight = np.ones(int(keep.sum()))
        if keep.sum() >= 5 and len(lo):
            groups.append(dict(t=t[keep], w=weight, lo=lo, hi=hi))
            # The time by which a tenth of the exposed time of the first hour has gone by.
            early = np.cumsum(np.where(lo < 3600, hi - lo, 0))
            starts.append(float(lo[min(np.searchsorted(early, 0.1 * max(early[-1], 1e-9)), len(lo) - 1)]))
    return groups, starts


def simulate(groups: list[dict], c: float, p: float, rng) -> list[dict]:
    """Event times drawn from a known Omori-Utsu law inside the same exposure, for checking the method."""
    out = []
    for g in groups:
        share = integral(g["lo"], g["hi"], c, p)
        k = rng.choice(len(share), size=len(g["t"]), p=share / share.sum())
        lo, hi, u = g["lo"][k], g["hi"][k], rng.uniform(size=len(k))
        if abs(p - 1) < 1e-6:
            t = (lo + c) * ((hi + c) / (lo + c)) ** u - c
        else:
            t = ((lo + c) ** (1 - p) + u * ((hi + c) ** (1 - p) - (lo + c) ** (1 - p))) ** (1 / (1 - p)) - c
        out.append(dict(g, t=t, w=np.ones(len(k))))
    return out


def show(fit: dict) -> str:
    low = "0" if fit["c_low"] is None else f"{fit['c_low']:.0f}"
    high = "none" if fit["c_high"] is None else f"{fit['c_high']:.0f}"
    return f"n {fit['events']:5d} c {fit['c']:7.1f} s [{low}, {high}] p {fit['p']:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", help="folder with one sub-folder per mainshock (m64, m71)")
    parser.add_argument("--cutoffs", default="2.5,3.0,3.5,4.0")
    parser.add_argument(
        "--by-time", action="store_true", help="separate detection models for 0-30 min, 30 min-2 h, later"
    )
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    shocks = {path.name: load(str(path)) for path in sorted(Path(args.folder).iterdir()) if path.is_dir()}
    result = dict(detection=[], fits=[])
    for band in BANDS:
        betas = {}
        for arm in ARMS:
            pooled = [detection_data(stations, arm, band) for stations in shocks.values()]
            whole = fit_detection(*map(np.concatenate, zip(*pooled, strict=True)))
            betas[arm] = lambda x, t, whole=whole: detection(whole, x)
            if args.by_time:
                pieces = []
                for window in WINDOWS:
                    part = [detection_data(stations, arm, band, window) for stations in shocks.values()]
                    pieces.append(fit_detection(*map(np.concatenate, zip(*part, strict=True))))
                betas[arm] = lambda x, t, pieces=pieces: np.select(
                    [t < WINDOWS[0][1], t < WINDOWS[1][1]],
                    [detection(pieces[0], x), detection(pieces[1], x)],
                    detection(pieces[2], x),
                )
            row = dict(band=band, arm=arm, beta=whole.tolist())
            for label, window in (("first 30 min", (0, 1800)), ("after 2 h", (7200, 1e9))):
                part = [detection_data(stations, arm, band, window) for stations in shocks.values()]
                beta = fit_detection(*map(np.concatenate, zip(*part, strict=True)))
                row[label] = dict(half_db=float(-20 * beta[0] / beta[1]), ceiling=float(1 / (1 + np.exp(-beta[2]))))
            result["detection"].append(row)
            print(
                f"detection {band:5s} {arm:12s} half at {-20 * whole[0] / whole[1]:.1f} dB; "
                f"first 30 min {row['first 30 min']['half_db']:.1f} dB (ceiling "
                f"{row['first 30 min']['ceiling']:.2f}), after 2 h {row['after 2 h']['half_db']:.1f} dB",
                flush=True,
            )
        for shock, stations in shocks.items():
            # A mainshock without its own catalogued picks borrows the lines of the M6.4 (same stations).
            own = all(len(s["calibration"]) >= 20 for s in stations.values())
            lines = magnitude_lines(stations if own else shocks["m64"], band)
            for cutoff in [float(x) for x in args.cutoffs.split(",")]:
                for arm in ARMS:
                    row = dict(mainshock=shock, band=band, cutoff=cutoff, arm=arm)
                    for kind in ("raw", "corrected"):
                        groups, starts = groups_for(stations, lines, betas[arm], arm, band, cutoff, kind == "corrected")
                        if sum(len(g["t"]) for g in groups) < 50:
                            continue
                        row[kind] = dict(fit_omori(groups), stations=len(groups), start=float(np.median(starts)))
                    result["fits"].append(row)
                    text = "  ".join(
                        f"{kind}: {show(row[kind])} from {row[kind]['start']:.0f} s"
                        for kind in ("raw", "corrected")
                        if kind in row
                    )
                    print(f"{shock} {band:5s} M>={cutoff} {arm:12s} {text}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
