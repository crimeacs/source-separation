"""Separation metrics and permutation-invariant training (PIT) loss.

All functions take tensors shaped ``[batch, sources, time]`` and are
device-agnostic. Metrics are always evaluated in float32, so they stay finite
under 16-bit mixed precision.
"""

from __future__ import annotations

from itertools import permutations

import torch
from torch import Tensor, nn

EPS = 1e-8

SILENCE_FLOOR = 1e-3  # an output for an absent source earns at most 30 dB

__all__ = ["PITLoss", "pairwise_si_sdr", "pairwise_snr", "pit", "si_sdr", "silence", "snr"]


def _prepare(estimate: Tensor, target: Tensor, zero_mean: bool) -> tuple[Tensor, Tensor]:
    if estimate.shape != target.shape:
        raise ValueError(f"shape mismatch: estimate {tuple(estimate.shape)} vs target {tuple(target.shape)}")
    estimate, target = estimate.float(), target.float()
    if zero_mean:
        estimate = estimate - estimate.mean(dim=-1, keepdim=True)
        target = target - target.mean(dim=-1, keepdim=True)
    return estimate, target


def si_sdr(estimate: Tensor, target: Tensor, zero_mean: bool = True, eps: float = EPS) -> Tensor:
    """Scale-invariant signal-to-distortion ratio in dB (Le Roux et al., 2019).

    Computed over the last dimension; returns a tensor with that dimension removed.
    """
    estimate, target = _prepare(estimate, target, zero_mean)
    alpha = (estimate * target).sum(-1, keepdim=True) / (target.pow(2).sum(-1, keepdim=True) + eps)
    projection = alpha * target
    noise = estimate - projection
    ratio = (projection.pow(2).sum(-1) + eps) / (noise.pow(2).sum(-1) + eps)
    return 10 * torch.log10(ratio)


def snr(estimate: Tensor, target: Tensor, zero_mean: bool = True, eps: float = EPS) -> Tensor:
    """Plain signal-to-noise ratio in dB. Unlike SI-SDR it penalises amplitude errors."""
    estimate, target = _prepare(estimate, target, zero_mean)
    ratio = (target.pow(2).sum(-1) + eps) / ((estimate - target).pow(2).sum(-1) + eps)
    return 10 * torch.log10(ratio)


def silence(estimate: Tensor, mixture: Tensor, floor: float = SILENCE_FLOOR, eps: float = EPS) -> Tensor:
    """Score in dB of an output whose source is absent: how far below the mixture it stays.

    ``10 log10(|mixture|^2 / (|estimate|^2 + floor |mixture|^2))``, so an output as loud as the
    mixture scores about 0 dB and a silent one ``-10 log10(floor)`` (Wisdom et al., 2021).
    ``estimate`` is ``[batch, sources, time]`` and ``mixture`` ``[batch, time]``; returns ``[batch, sources]``.
    """
    power = mixture.float().pow(2).sum(-1).unsqueeze(1)
    return 10 * torch.log10((power + eps) / (estimate.float().pow(2).sum(-1) + floor * power + eps))


def _pairwise(metric, estimate: Tensor, target: Tensor, **kwargs) -> Tensor:
    # result[b, i, j] = metric(estimate[b, i], target[b, j])
    n_src = target.shape[1]
    est = estimate.unsqueeze(2).expand(-1, -1, n_src, -1)
    tgt = target.unsqueeze(1).expand(-1, n_src, -1, -1)
    return metric(est, tgt, **kwargs)


def pairwise_si_sdr(estimate: Tensor, target: Tensor, **kwargs) -> Tensor:
    """``[B, C, C]`` matrix with entry ``[b, i, j] = si_sdr(estimate[b, i], target[b, j])``."""
    return _pairwise(si_sdr, estimate, target, **kwargs)


def pairwise_snr(estimate: Tensor, target: Tensor, **kwargs) -> Tensor:
    """``[B, C, C]`` matrix with entry ``[b, i, j] = snr(estimate[b, i], target[b, j])``."""
    return _pairwise(snr, estimate, target, **kwargs)


def pit(pairwise: Tensor, fixed_last: int = 0) -> tuple[Tensor, Tensor]:
    """Find the best source permutation for each batch item.

    Args:
        pairwise: ``[B, C, C]`` scores (higher is better), ``[b, i, j]`` scoring
            estimate ``i`` against target ``j``.
        fixed_last: the last ``fixed_last`` sources keep their position; only the others are
            searched. Used when, say, the noise always belongs in the last output.

    Returns:
        ``best_score`` ``[B]``: mean score over sources under the best permutation.
        ``best_perm`` ``[B, C]``: ``best_perm[b, j]`` is the index of the estimate
        assigned to target ``j``, so ``estimate.gather(1, ...)`` aligns estimates
        with targets (see :func:`reorder`).
    """
    n_src = pairwise.shape[-1]
    free = n_src - fixed_last
    tail = tuple(range(free, n_src))
    perms = torch.tensor([p + tail for p in permutations(range(free))], device=pairwise.device)  # [P, C]
    target_idx = torch.arange(n_src, device=pairwise.device)
    scores = pairwise[:, perms, target_idx].mean(-1)  # [B, P]
    best_score, best_idx = scores.max(dim=1)
    return best_score, perms[best_idx]


def reorder(estimate: Tensor, perm: Tensor) -> Tensor:
    """Reorder ``estimate`` ``[B, C, T]`` so that channel ``j`` matches target ``j``."""
    index = perm.unsqueeze(-1).expand(-1, -1, estimate.shape[-1])
    return estimate.gather(1, index)


class PITLoss(nn.Module):
    """Negative SI-SDR (or SNR) under the best source permutation.

    Args:
        metric: ``"si_sdr"`` (scale-invariant, the paper's choice) or ``"snr"``
            (scale-aware; preferable when absolute amplitudes matter).
        permutation_invariant: if ``False`` the sources are assumed to be in a
            fixed order (e.g. ``[earthquake, noise]`` for denoising) and no
            permutation search is done.
        zero_mean: remove the mean of each trace before computing the metric.
        fixed_last: with ``permutation_invariant``, the number of trailing sources whose
            position is known and left out of the search (see :func:`pit`).

    ``forward`` returns ``(loss, reordered_estimate, score)`` where ``score``
    ``[B]`` is the per-item metric in dB averaged over sources.

    A target that is all zeros means the source is absent. Neither metric is defined for it, so
    when ``mixture`` is passed such a source is scored with :func:`silence` instead: the output
    assigned to it should stay quiet.
    """

    def __init__(
        self, metric: str = "si_sdr", permutation_invariant: bool = True, zero_mean: bool = True, fixed_last: int = 0
    ):
        super().__init__()
        if metric not in ("si_sdr", "snr"):
            raise ValueError(f"unknown metric {metric!r}; expected 'si_sdr' or 'snr'")
        self.metric = metric
        self.permutation_invariant = permutation_invariant
        self.zero_mean = zero_mean
        self.fixed_last = fixed_last

    def forward(self, estimate: Tensor, target: Tensor, mixture: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        fn = si_sdr if self.metric == "si_sdr" else snr
        absent = target.float().pow(2).sum(-1) <= 1e-12 if mixture is not None else None  # [B, C]
        if absent is not None and not absent.any():
            absent = None
        if not self.permutation_invariant:
            score = fn(estimate, target, zero_mean=self.zero_mean)
            if absent is not None:
                score = torch.where(absent, silence(estimate, mixture), score)
            score = score.mean(-1)
            return -score.mean(), estimate, score
        pairwise = _pairwise(fn, estimate, target, zero_mean=self.zero_mean)
        if absent is not None:  # column j is target j: any output assigned to it should stay quiet
            quiet = silence(estimate, mixture).unsqueeze(2).expand_as(pairwise)
            pairwise = torch.where(absent.unsqueeze(1).expand_as(pairwise), quiet, pairwise)
        score, perm = pit(pairwise, self.fixed_last)
        return -score.mean(), reorder(estimate, perm), score
