"""Overlap benchmark: what does a phase picker lose when two earthquakes overlap?

Two recorded three-component events ``A`` and ``B`` are summed with a known
spacing between their P arrivals and a known amplitude ratio, so every P and S
arrival time is known exactly. A picker is then run on

* each event alone (which arrivals are pickable at all),
* the raw mixture (what overlap destroys), and
* the outputs of a separation model (what separation gives back).

Everything here is plain numpy so that it can be tested without a GPU, a
picker or network access.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPACINGS_S = (2.0, 5.0, 10.0, 20.0, 30.0)  # P of B minus P of A
RATIOS_DB = (0.0, -6.0, -12.0, -20.0)  # level of B relative to A
PHASES = ("P", "S")


@dataclass
class Mixture:
    """One synthetic overlap. Arrival samples are ``nan`` when outside the window."""

    pair: int
    spacing_s: float
    ratio_db: float
    events: np.ndarray  # [2, 3, T] the two events as they enter the mixture (A, B)
    arrivals: np.ndarray  # [2, 2] sample of (P, S) for A and for B

    @property
    def data(self) -> np.ndarray:  # [3, T]
        return self.events.sum(axis=0)


def prepare(trace: np.ndarray, shift: int) -> np.ndarray:
    """Demean, taper, scale to unit RMS over all components and delay by ``shift`` samples."""
    trace = trace.astype(np.float64)
    trace = trace - trace.mean(axis=-1, keepdims=True)
    n = trace.shape[-1]
    edge = max(int(0.01 * n), 1)
    window = np.ones(n)
    ramp = 0.5 * (1 - np.cos(np.pi * np.arange(edge) / edge))
    window[:edge], window[-edge:] = ramp, ramp[::-1]
    trace = trace * window
    trace = trace / max(float(np.sqrt(np.mean(trace**2))), 1e-12)
    out = np.zeros_like(trace)
    if shift < n:
        out[..., shift:] = trace[..., : n - shift]
    return out.astype(np.float32)


def build_mixtures(
    events: np.ndarray,
    p: np.ndarray,
    s: np.ndarray,
    n_pairs: int,
    sampling_rate: float = 100.0,
    spacings_s=SPACINGS_S,
    ratios_db=RATIOS_DB,
    seed: int = 2026,
) -> list[Mixture]:
    """Build every spacing and ratio for ``n_pairs`` random pairs of events ``[n, 3, T]``.

    The same pairs are used for every condition, so conditions differ only in
    spacing and level. ``p`` and ``s`` are arrival samples in the original traces.
    """
    rng = np.random.default_rng(seed)
    n, _, length = events.shape
    mixtures: list[Mixture] = []
    pair = 0
    while pair < n_pairs:
        a, b = rng.choice(n, size=2, replace=False)
        shift_a = int(rng.integers(0, int(5 * sampling_rate)))
        ok = True
        built = []
        for spacing in spacings_s:
            shift_b = int(round(p[a] + shift_a + spacing * sampling_rate - p[b]))
            if shift_b < 0 or p[b] + shift_b > length - 5 * sampling_rate:
                ok = False
                break
            first, second = prepare(events[a], shift_a), prepare(events[b], shift_b)
            arrivals = np.array([[p[a] + shift_a, s[a] + shift_a], [p[b] + shift_b, s[b] + shift_b]], dtype=float)
            arrivals[(arrivals > length - sampling_rate) | ~np.isfinite(arrivals)] = np.nan
            for ratio in ratios_db:
                scaled = np.stack([first, second * 10 ** (ratio / 20)])
                built.append(Mixture(pair, float(spacing), float(ratio), scaled, arrivals.copy()))
        if ok:
            mixtures += built
            pair += 1
    return mixtures


def envelope(x: np.ndarray, width: int) -> np.ndarray:
    kernel = np.ones(width) / width
    return np.apply_along_axis(lambda v: np.convolve(np.abs(v), kernel, mode="same"), -1, x)


def align_components(estimates: np.ndarray, sampling_rate: float = 100.0) -> np.ndarray:
    """Give the outputs of every component the output order of the first component.

    ``estimates`` is ``[components, sources, T]`` from a single-channel model
    applied to each component on its own, so each component has its own
    arbitrary order. No ground truth is used: outputs are matched by the
    similarity of their smoothed envelopes.
    """
    from itertools import permutations

    reference = envelope(estimates[0], int(sampling_rate))
    out = estimates.copy()
    n_sources = estimates.shape[1]
    for c in range(1, estimates.shape[0]):
        env = envelope(estimates[c], int(sampling_rate))
        corr = np.corrcoef(np.concatenate([reference, env]))[:n_sources, n_sources:]
        best = max(permutations(range(n_sources)), key=lambda perm: sum(corr[i, j] for i, j in enumerate(perm)))
        out[c] = estimates[c][list(best)]
    return out


def separate_windows(module, segments: np.ndarray, sampling_rate: float = 100.0, device: str = "cpu", batch: int = 96):
    """Separate station windows ``[windows, 3, T]`` into ``[windows, 3, sources, T]``.

    A three-component model takes every window whole and returns each source on all components.
    A one-component model takes the components one by one, and its outputs are then put in one
    order per window with :func:`align_components`.
    """
    import torch

    windows, components, length = segments.shape
    data = torch.from_numpy(np.ascontiguousarray(segments, dtype=np.float32))
    together = getattr(module.hparams, "n_channels", 1) == components
    if not together:
        data = data.reshape(-1, length)
    with torch.no_grad():
        out = torch.cat([module(data[i : i + batch].to(device)).float().cpu() for i in range(0, len(data), batch)])
    out = out.numpy()
    if together:
        return out.transpose(0, 2, 1, 3)  # [windows, sources, 3, T] -> [windows, 3, sources, T]
    out = out.reshape(windows, components, out.shape[1], length)
    return np.stack([align_components(item, sampling_rate) for item in out])


def merge_picks(picks: list[tuple[str, float]], tolerance: float) -> list[tuple[str, float]]:
    """Collapse picks of the same phase that are closer than ``tolerance`` samples."""
    merged: list[tuple[str, float]] = []
    for phase, sample in sorted(picks, key=lambda x: (x[0], x[1])):
        if merged and merged[-1][0] == phase and sample - merged[-1][1] <= tolerance:
            continue
        merged.append((phase, sample))
    return merged


def score(picks: list[tuple[str, float]], arrivals: np.ndarray, tolerance: float) -> tuple[np.ndarray, int, int]:
    """Which arrivals were picked, and how many picks matched nothing.

    Returns ``found [events, 2]`` (bool), the number of picks and the number of
    picks farther than ``tolerance`` samples from every arrival of their phase.
    """
    picks = merge_picks(picks, tolerance)
    found = np.zeros(arrivals.shape, dtype=bool)
    false = 0
    for phase, sample in picks:
        column = PHASES.index(phase)
        distance = np.abs(arrivals[:, column] - sample)
        if np.nanmin(distance) <= tolerance if np.isfinite(distance).any() else False:
            found[int(np.nanargmin(distance)), column] = True
        else:
            false += 1
    return found, len(picks), false
