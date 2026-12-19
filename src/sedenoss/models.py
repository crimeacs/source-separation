"""Time-domain dual-path RNN separator (the SEDENOSS network).

The network follows DPRNN-TasNet (Luo, Chen & Yoshioka, 2020): a learned 1-D
convolutional encoder, a stack of dual-path recurrent blocks that operate on
overlapping chunks of the encoded sequence, source masks, and a learned linear
decoder with overlap-add. The seismic-specific choices from the paper are kept:
a very short encoder window, Mish activations, a gated output layer, and masks
that are a softmax across sources, so the estimated sources always sum to the
decoded mixture.
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["DPRNNTasNet"]


class Encoder(nn.Module):
    """Learned analysis filterbank: ``[B, components, T] -> [B, N, L]`` with 50 % overlap.

    All components of a station go through one set of filters, so a filter can respond to
    how the ground moves in three dimensions and not only to one trace.
    """

    def __init__(self, window: int, n_filters: int, n_channels: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(n_channels, n_filters, kernel_size=window, stride=max(window // 2, 1), bias=False)
        self.activation = nn.Mish()

    def forward(self, mixture: Tensor) -> Tensor:
        return self.activation(self.conv(mixture))


class Decoder(nn.Module):
    """Learned synthesis filterbank: masked ``[B, C, N, L] -> [B, C, components, T]`` by overlap-add."""

    def __init__(self, window: int, n_filters: int, n_channels: int = 1):
        super().__init__()
        self.window = window
        self.n_channels = n_channels
        self.stride = max(window // 2, 1)
        self.basis = nn.Linear(n_filters, window * n_channels, bias=False)

    def forward(self, mixture_w: Tensor, masks: Tensor) -> Tensor:
        source_w = mixture_w.unsqueeze(1) * masks  # [B, C, N, L]
        batch, n_src, _, n_frames = source_w.shape
        frames = self.basis(source_w.transpose(2, 3))  # [B, C, L, components * W]
        frames = frames.reshape(batch * n_src, n_frames, self.n_channels, self.window)
        frames = frames.permute(0, 2, 3, 1).reshape(-1, self.window, n_frames)  # [B*C*components, W, L]
        length = (n_frames - 1) * self.stride + self.window
        out = F.fold(frames, output_size=(1, length), kernel_size=(1, self.window), stride=(1, self.stride))
        return out.reshape(batch, n_src, self.n_channels, length)


class _ProjectedRNN(nn.Module):
    """One recurrent layer followed by a linear projection back to the input size."""

    def __init__(self, rnn_type: str, input_size: int, hidden_size: int, bidirectional: bool):
        super().__init__()
        if rnn_type not in ("LSTM", "GRU", "RNN"):
            raise ValueError(f"rnn_type must be 'LSTM', 'GRU' or 'RNN', got {rnn_type!r}")
        self.rnn = getattr(nn, rnn_type)(input_size, hidden_size, batch_first=True, bidirectional=bidirectional)
        self.proj = nn.Linear(hidden_size * (2 if bidirectional else 1), input_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(self.rnn(x)[0])


class DualPathBlock(nn.Module):
    """Intra-chunk RNN then inter-chunk RNN, each with a residual connection.

    Input and output are ``[B, N, K, S]``: ``K`` samples per chunk, ``S`` chunks.
    """

    def __init__(self, rnn_type: str, feature_dim: int, hidden_dim: int, dropout: float, bidirectional: bool):
        super().__init__()
        # The intra-chunk RNN always sees the whole chunk, so it is bidirectional.
        self.intra_rnn = _ProjectedRNN(rnn_type, feature_dim, hidden_dim, bidirectional=True)
        self.inter_rnn = _ProjectedRNN(rnn_type, feature_dim, hidden_dim, bidirectional=bidirectional)
        self.intra_norm = nn.GroupNorm(1, feature_dim, eps=1e-8)
        self.inter_norm = nn.GroupNorm(1, feature_dim, eps=1e-8)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        batch, n, k, s = x.shape
        intra = x.permute(0, 3, 2, 1).reshape(batch * s, k, n)
        intra = self.dropout(self.intra_rnn(intra))
        intra = intra.reshape(batch, s, k, n).permute(0, 3, 2, 1)
        x = x + self.intra_norm(intra)

        inter = x.permute(0, 2, 3, 1).reshape(batch * k, s, n)
        inter = self.dropout(self.inter_rnn(inter))
        inter = inter.reshape(batch, k, s, n).permute(0, 3, 1, 2)
        return x + self.inter_norm(inter)


def segment(x: Tensor, chunk_size: int) -> tuple[Tensor, int]:
    """Split ``[B, N, L]`` into half-overlapping chunks ``[B, N, K, S]``.

    The sequence is zero-padded so that every frame is covered by exactly two
    chunks. Returns the chunks and the amount of right padding added.
    """
    hop = chunk_size // 2
    length = x.shape[-1]
    rest = (-length) % hop
    x = F.pad(x, (hop, hop + rest))
    return x.unfold(-1, chunk_size, hop).transpose(2, 3).contiguous(), rest


def overlap_add(chunks: Tensor, rest: int) -> Tensor:
    """Inverse of :func:`segment` up to a factor of two: ``[B, N, K, S] -> [B, N, L]``."""
    batch, n, k, s = chunks.shape
    hop = k // 2
    length = (s - 1) * hop + k
    x = F.fold(chunks.reshape(batch, n * k, s), output_size=(1, length), kernel_size=(1, k), stride=(1, hop))
    x = x.reshape(batch, n, length)
    return x[..., hop : length - hop - rest]


class DPRNNTasNet(nn.Module):
    """Dual-path RNN TasNet for seismic source separation at one station.

    Args:
        n_sources: number of sources to estimate.
        enc_dim: number of encoder filters.
        feature_dim: bottleneck width inside the dual-path blocks.
        hidden_dim: RNN hidden size (per direction).
        n_layers: number of dual-path blocks.
        chunk_size: dual-path chunk length in encoder frames (must be even).
        window: encoder window in samples. The paper uses 2.
        rnn_type: ``"LSTM"``, ``"GRU"`` or ``"RNN"``.
        bidirectional: whether the inter-chunk RNN is bidirectional (non-causal).
        dropout: dropout on the RNN outputs.
        n_channels: number of components of the station that are separated together.
            With 1 the input is ``[B, T]`` and the output ``[B, n_sources, T]``. With more,
            the input is ``[B, n_channels, T]`` and the output ``[B, n_sources, n_channels, T]``:
            one mask per source is applied to a representation shared by all components, so
            a source keeps the same position in the output on every component.

    The output is in the scale of the input.
    """

    def __init__(
        self,
        n_sources: int = 2,
        enc_dim: int = 128,
        feature_dim: int = 128,
        hidden_dim: int = 64,
        n_layers: int = 1,
        chunk_size: int = 200,
        window: int = 2,
        rnn_type: str = "LSTM",
        bidirectional: bool = True,
        dropout: float = 0.0,
        n_channels: int = 1,
    ):
        super().__init__()
        if window < 2 or window % 2:
            raise ValueError(f"window must be an even number >= 2, got {window}")
        if chunk_size < 2 or chunk_size % 2:
            raise ValueError(f"chunk_size must be an even number >= 2, got {chunk_size}")
        self.n_sources = n_sources
        self.n_channels = n_channels
        self.enc_dim = enc_dim
        self.feature_dim = feature_dim
        self.chunk_size = chunk_size
        self.window = window
        self.stride = window // 2

        self.encoder = Encoder(window, enc_dim, n_channels)
        self.enc_norm = nn.GroupNorm(1, enc_dim, eps=1e-8)
        self.bottleneck = nn.Conv1d(enc_dim, feature_dim, 1, bias=False)
        self.blocks = nn.ModuleList(
            DualPathBlock(rnn_type, feature_dim, hidden_dim, dropout, bidirectional) for _ in range(n_layers)
        )
        self.to_sources = nn.Sequential(nn.Mish(), nn.Conv2d(feature_dim, feature_dim * n_sources, 1))
        self.out_tanh = nn.Sequential(nn.Conv1d(feature_dim, feature_dim, 1), nn.Tanh())
        self.out_gate = nn.Sequential(nn.Conv1d(feature_dim, feature_dim, 1), nn.Sigmoid())
        self.mask_conv = nn.Conv1d(feature_dim, enc_dim, 1, bias=False)
        self.decoder = Decoder(window, enc_dim, n_channels)

    def forward(self, mixture: Tensor) -> Tensor:
        single = self.n_channels == 1 and mixture.dim() == 2
        if single:
            mixture = mixture.unsqueeze(1)
        if mixture.dim() != 3 or mixture.shape[1] != self.n_channels:
            expected = "[batch, time]" if self.n_channels == 1 else f"[batch, {self.n_channels}, time]"
            raise ValueError(f"expected input of shape {expected}, got {tuple(mixture.shape)}")
        batch, _, n_samples = mixture.shape

        # One amplitude scale per station record, shared by its components so their ratios
        # are kept; undone at the output. Seismic amplitudes span many orders of magnitude,
        # so the network never sees them.
        scale = mixture.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        mixture = mixture / scale

        # Pad so the encoder frames tile the signal exactly, with a half-window
        # margin on both sides so edge samples get the same overlap as the rest.
        rest = (-n_samples) % self.stride
        mixture = F.pad(mixture, (self.stride, self.stride + rest))

        mixture_w = self.encoder(mixture)  # [B, E, L]
        features = self.bottleneck(self.enc_norm(mixture_w))  # [B, N, L]

        chunks, chunk_rest = segment(features, self.chunk_size)  # [B, N, K, S]
        for block in self.blocks:
            chunks = block(chunks)
        chunks = self.to_sources(chunks)  # [B, C*N, K, S]
        chunks = chunks.reshape(batch * self.n_sources, self.feature_dim, self.chunk_size, -1)
        features = overlap_add(chunks, chunk_rest)  # [B*C, N, L]

        features = self.out_tanh(features) * self.out_gate(features)
        score = self.mask_conv(features).reshape(batch, self.n_sources, self.enc_dim, -1)

        # Softmax across sources with a per-example temperature. The original
        # code divided by the standard deviation of the whole batch, which made
        # each prediction depend on the other items in the batch.
        temperature = score.flatten(1).std(dim=1).clamp_min(1e-8).view(batch, 1, 1, 1)
        masks = F.softmax(score / temperature, dim=1)

        estimates = self.decoder(mixture_w, masks)  # [B, C, components, T + padding]
        estimates = estimates[..., self.stride : self.stride + n_samples] * scale.unsqueeze(1)
        return estimates.squeeze(2) if single else estimates
