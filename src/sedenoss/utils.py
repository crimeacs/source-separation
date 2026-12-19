"""Plotting helpers."""

from __future__ import annotations

import numpy as np
from torch import Tensor

__all__ = ["plot_separation"]


def plot_separation(sources: Tensor, estimates: Tensor, sampling_rate: float = 1.0, names: list[str] | None = None):
    """Plot true and estimated sources of one example, plus the mixture and its residual.

    Args:
        sources: ``[n_sources, time]`` ground-truth sources.
        estimates: ``[n_sources, time]`` estimates, already aligned with ``sources``.
        sampling_rate: in Hz, for the time axis.
        names: optional label for each source.

    Returns:
        The matplotlib ``Figure``.
    """
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    sources = sources.detach().float().cpu().numpy()
    estimates = estimates.detach().float().cpu().numpy()
    n_sources, n_samples = sources.shape
    names = names or [f"Source {i + 1}" for i in range(n_sources)]
    time = np.arange(n_samples) / sampling_rate

    fig, axes = plt.subplots(n_sources + 2, 1, figsize=(10, 2 * (n_sources + 2)), sharex=True, constrained_layout=True)
    for ax, name, true, est in zip(axes, names, sources, estimates, strict=False):
        ax.plot(time, true, color="0.55", lw=1.2, label="true")
        ax.plot(time, est, color="C3", lw=0.7, label="estimate")
        ax.set_title(name, loc="left", fontsize=10)
        ax.legend(loc="upper right", fontsize=8, frameon=False, ncols=2)
    mixture = sources.sum(axis=0)
    axes[-2].plot(time, mixture, color="k", lw=0.7)
    axes[-2].set_title("Mixture (network input)", loc="left", fontsize=10)
    axes[-1].plot(time, mixture - estimates.sum(axis=0), color="C4", lw=0.7)
    axes[-1].set_title("Mixture minus sum of estimates", loc="left", fontsize=10)
    axes[-1].set_xlabel("Time (s)" if sampling_rate != 1.0 else "Sample")
    return fig
