"""Time-frequency dual-path transformer separator.

A compact model in the family of TF-GridNet (Wang et al., 2023) and
TF-Locoformer (Saijo et al., 2024): the mixture is taken to the short-time
Fourier domain, and a stack of blocks alternately models each time frame along
frequency and each frequency bin along time, using self-attention with rotary
position embeddings followed by a convolutional feed-forward layer. The network
predicts the complex spectrogram of every source directly (complex spectral
mapping), which is then inverted to waveforms.

Optionally, the last ``n_slot_layers`` blocks work on one stream per source and
attend jointly across the streams, so the estimates are separated inside the
network rather than only by the final linear layer. This follows the "De-Mix"
bottleneck of DeFormer (Tal & Adi, 2026), which was designed for music stems.

This is an independent, simplified implementation, not a port of any of these models.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["TFSeparator"]


def _rotate(x: Tensor, n_streams: int = 1) -> Tensor:
    """Apply rotary position embeddings to ``[..., seq, dim]`` (``dim`` even).

    With ``n_streams > 1`` the sequence is ``n_streams`` equal-length streams laid
    end to end, and positions restart in every stream, so the same instant (or
    frequency) has the same phase in all of them.
    """
    seq, dim = x.shape[-2], x.shape[-1]
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim))
    position = torch.arange(seq // n_streams, device=x.device, dtype=torch.float32).repeat(n_streams)
    angles = position[:, None] * inv_freq[None, :]
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class _PathBlock(nn.Module):
    """Pre-norm self-attention and convolutional feed-forward over ``[N, seq, dim]``."""

    def __init__(self, dim: int, n_heads: int, hidden_dim: int, dropout: float):
        super().__init__()
        if dim % n_heads or (dim // n_heads) % 2:
            raise ValueError(f"feature_dim / n_heads must be an even integer, got {dim} / {n_heads}")
        self.n_heads = n_heads
        self.dropout = dropout
        self.attn_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim)
        self.ffn_norm = nn.LayerNorm(dim)
        # Gated (SwiGLU-style) feed-forward with a short convolution for local context.
        self.ffn_in = nn.Conv1d(dim, 2 * hidden_dim, kernel_size=3, padding=1)
        self.ffn_out = nn.Conv1d(hidden_dim, dim, kernel_size=3, padding=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, n_streams: int = 1) -> Tensor:
        n, seq, dim = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).reshape(n, seq, 3, self.n_heads, dim // self.n_heads).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [N, heads, seq, head_dim]
        attn = F.scaled_dot_product_attention(
            _rotate(q, n_streams), _rotate(k, n_streams), v, dropout_p=self.dropout if self.training else 0.0
        )
        x = x + self.drop(self.attn_out(attn.transpose(1, 2).reshape(n, seq, dim)))

        h = self.ffn_in(self.ffn_norm(x).transpose(1, 2))
        gate, value = h.chunk(2, dim=1)
        return x + self.drop(self.ffn_out(F.silu(gate) * value).transpose(1, 2))


class _DualPathBlock(nn.Module):
    """Frequency path then time path over ``[B, streams, frames, bins, dim]``.

    Each path attends jointly over all streams: its sequences are the streams
    laid end to end along the path's axis.
    """

    def __init__(self, dim: int, n_heads: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.freq = _PathBlock(dim, n_heads, hidden_dim, dropout)
        self.time = _PathBlock(dim, n_heads, hidden_dim, dropout)

    def forward(self, x: Tensor) -> Tensor:
        b, k, t, f, d = x.shape
        x = self.freq(x.transpose(1, 2).reshape(b * t, k * f, d), k).reshape(b, t, k, f, d)
        x = self.time(x.permute(0, 3, 2, 1, 4).reshape(b * f, k * t, d), k).reshape(b, f, k, t, d)
        return x.permute(0, 2, 3, 1, 4)


class TFSeparator(nn.Module):
    """Time-frequency dual-path transformer for single-channel separation.

    Args:
        n_sources: number of sources to estimate.
        n_fft: STFT window length in samples.
        hop_length: STFT hop in samples.
        feature_dim: embedding size of every time-frequency bin.
        hidden_dim: hidden size of the feed-forward layers.
        n_layers: number of dual-path blocks.
        n_heads: attention heads.
        dropout: dropout inside the blocks.
        n_slot_layers: how many of the ``n_layers`` blocks (the last ones) run on
            one stream per source with joint attention across streams. ``0``
            keeps a single stream and splits the sources at the output layer.
        mixture_consistency: spread the residual ``mixture - sum(estimates)``
            equally over the estimates, so that they add up to the input exactly.

    Input is ``[B, T]``; output is ``[B, n_sources, T]`` in the scale of the input.
    """

    def __init__(
        self,
        n_sources: int = 2,
        n_fft: int = 64,
        hop_length: int = 16,
        feature_dim: int = 96,
        hidden_dim: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        dropout: float = 0.0,
        n_slot_layers: int = 0,
        mixture_consistency: bool = False,
    ):
        super().__init__()
        if not 0 <= n_slot_layers <= n_layers:
            raise ValueError(f"n_slot_layers must be between 0 and n_layers, got {n_slot_layers}")
        if hop_length > n_fft // 2:
            raise ValueError("hop_length must be at most n_fft / 2 for the Hann window to be invertible")
        self.n_sources = n_sources
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("stft_window", torch.hann_window(n_fft), persistent=False)
        self.embed = nn.Sequential(nn.Conv2d(2, feature_dim, 3, padding=1), nn.GroupNorm(1, feature_dim, eps=1e-8))
        self.blocks = nn.ModuleList(_DualPathBlock(feature_dim, n_heads, hidden_dim, dropout) for _ in range(n_layers))
        self.n_slot_layers = n_slot_layers
        self.mixture_consistency = mixture_consistency
        self.out_norm = nn.LayerNorm(feature_dim)
        if n_slot_layers:
            # Every time-frequency bin is expanded into one stream per source; a
            # learned embedding tells the streams apart. All streams share the readout.
            self.expand = nn.Linear(feature_dim, n_sources * feature_dim)
            self.slot_embedding = nn.Parameter(0.02 * torch.randn(n_sources, 1, 1, feature_dim))
            self.out = nn.Linear(feature_dim, 2)
        else:
            self.out = nn.Linear(feature_dim, 2 * n_sources)

    def forward(self, mixture: Tensor) -> Tensor:
        if mixture.dim() != 2:
            raise ValueError(f"expected input of shape [batch, time], got {tuple(mixture.shape)}")
        batch, n_samples = mixture.shape
        scale = mixture.float().pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
        # The STFT runs in float32 even under mixed precision.
        with torch.autocast(mixture.device.type, enabled=False):
            spec = torch.stft(
                (mixture.float() / scale),
                self.n_fft,
                self.hop_length,
                window=self.stft_window.float(),
                center=True,
                pad_mode="constant",
                return_complex=True,
            )  # [B, bins, frames]
        x = torch.view_as_real(spec).permute(0, 3, 2, 1)  # [B, 2, frames, bins]
        x = self.embed(x).permute(0, 2, 3, 1).unsqueeze(1)  # [B, 1, frames, bins, dim]
        frames, bins = x.shape[2], x.shape[3]
        n_trunk = len(self.blocks) - self.n_slot_layers
        for block in self.blocks[:n_trunk]:
            x = block(x)
        if self.n_slot_layers:
            x = self.expand(x[:, 0]).reshape(batch, frames, bins, self.n_sources, -1).permute(0, 3, 1, 2, 4)
            x = x + self.slot_embedding
            for block in self.blocks[n_trunk:]:
                x = block(x)
            x = self.out(self.out_norm(x))  # [B, C, frames, bins, 2]
        else:
            x = self.out(self.out_norm(x[:, 0])).reshape(batch, frames, bins, self.n_sources, 2).permute(0, 3, 1, 2, 4)
        x = x.float().transpose(2, 3).contiguous()  # [B, C, bins, frames, 2]
        with torch.autocast(mixture.device.type, enabled=False):
            est = torch.istft(
                torch.view_as_complex(x).reshape(batch * self.n_sources, bins, frames),
                self.n_fft,
                self.hop_length,
                window=self.stft_window.float(),
                center=True,
                length=n_samples,
            )
        est = est.reshape(batch, self.n_sources, n_samples)
        if self.mixture_consistency:
            residual = mixture.float() / scale - est.sum(dim=1)
            est = est + residual.unsqueeze(1) / self.n_sources
        return est * scale.unsqueeze(1).to(est.dtype)
