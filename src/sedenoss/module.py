"""Lightning training module."""

from __future__ import annotations

import lightning as L
import torch
from torch import Tensor

from sedenoss.loss import PITLoss, si_sdr
from sedenoss.models import DPRNNTasNet
from sedenoss.tfnet import TFSeparator
from sedenoss.utils import plot_separation

__all__ = ["Separator"]


class Separator(L.LightningModule):
    """Trains a separator on synthetic mixtures.

    Two architectures are available through ``arch``:

    * ``"dprnn"``: :class:`~sedenoss.models.DPRNNTasNet`, the network of the paper.
    * ``"tf"``: :class:`~sedenoss.tfnet.TFSeparator`, a time-frequency dual-path transformer.

    Args:
        arch: ``"dprnn"`` or ``"tf"``.
        n_sources: number of sources to estimate.
        feature_dim: width of the dual-path blocks.
        hidden_dim: RNN hidden size (``dprnn``) or feed-forward hidden size (``tf``).
        n_layers: number of dual-path blocks.
        dropout: dropout inside the dual-path blocks.
        enc_dim: ``dprnn`` only: number of encoder filters.
        chunk_size: ``dprnn`` only: chunk length in encoder frames.
        window: ``dprnn`` only: encoder window in samples.
        rnn_type: ``dprnn`` only: ``"LSTM"`` or ``"GRU"``.
        n_fft: ``tf`` only: STFT window in samples.
        hop_length: ``tf`` only: STFT hop in samples.
        n_heads: ``tf`` only: attention heads.
        n_slot_layers: ``tf`` only: number of final blocks that attend jointly across per-source streams.
        mixture_consistency: ``tf`` only: force the estimates to add up to the input.
        loss: ``"si_sdr"`` or ``"snr"``.
        permutation_invariant: search over source orderings when computing the
            loss. Turn off for denoising, where the order is always
            ``[earthquake, noise]``.
        lr: learning rate.
        weight_decay: AdamW weight decay.
        lr_gamma: multiplicative learning-rate decay applied after every epoch.
        sampling_rate: sampling rate in Hz; only used to label figures.
        plot_every_n_epochs: log a validation figure this often (0 disables).
        n_channels: ``dprnn`` only: components of a station separated together (1 or 3).
    """

    def __init__(
        self,
        arch: str = "dprnn",
        n_sources: int = 2,
        feature_dim: int = 128,
        hidden_dim: int = 64,
        n_layers: int = 1,
        dropout: float = 0.0,
        enc_dim: int = 128,
        chunk_size: int = 200,
        window: int = 2,
        rnn_type: str = "LSTM",
        n_fft: int = 64,
        hop_length: int = 16,
        n_heads: int = 4,
        n_slot_layers: int = 0,
        mixture_consistency: bool = False,
        loss: str = "si_sdr",
        permutation_invariant: bool = True,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        lr_gamma: float = 0.98,
        sampling_rate: float = 30.0,
        plot_every_n_epochs: int = 1,
        n_channels: int = 1,
        fixed_last_sources: int = 0,
    ):
        super().__init__()
        self.save_hyperparameters()
        if arch == "dprnn":
            self.model = DPRNNTasNet(
                n_sources=n_sources,
                enc_dim=enc_dim,
                feature_dim=feature_dim,
                hidden_dim=hidden_dim,
                n_layers=n_layers,
                chunk_size=chunk_size,
                window=window,
                rnn_type=rnn_type,
                dropout=dropout,
                n_channels=n_channels,
            )
        elif arch == "tf":
            if n_channels != 1:
                raise ValueError("the 'tf' model separates one component at a time; use arch='dprnn'")
            self.model = TFSeparator(
                n_sources=n_sources,
                n_fft=n_fft,
                hop_length=hop_length,
                feature_dim=feature_dim,
                hidden_dim=hidden_dim,
                n_layers=n_layers,
                n_heads=n_heads,
                dropout=dropout,
                n_slot_layers=n_slot_layers,
                mixture_consistency=mixture_consistency,
            )
        else:
            raise ValueError(f"arch must be 'dprnn' or 'tf', got {arch!r}")
        self.criterion = PITLoss(loss, permutation_invariant=permutation_invariant, fixed_last=fixed_last_sources)
        # Metrics are always reported with the best permutation so that runs
        # with different loss settings stay comparable.
        self.metric = PITLoss("si_sdr", permutation_invariant=True, fixed_last=fixed_last_sources)

    def forward(self, mixture: Tensor) -> Tensor:
        """Separate ``[batch, time]`` mixtures into ``[batch, n_sources, time]``.

        With ``n_channels > 1``: ``[batch, n_channels, time]`` into ``[batch, n_sources, n_channels, time]``.
        """
        return self.model(mixture)

    @torch.no_grad()
    def separate(self, mixture: Tensor) -> Tensor:
        """Inference helper: one record or a batch of them, returns sources on the CPU.

        A record is ``[time]``, or ``[n_channels, time]`` for a model of several components. Such a
        model also accepts ``[time]``: one component alone, returned as ``[n_sources, time]``.
        """
        was_training = self.training
        self.eval()
        n_channels = self.hparams.n_channels
        # A model of several components also takes one component alone ([time] or [batch, 1, time]):
        # it goes in as the first component with the others empty, and that component comes back.
        alone = n_channels > 1 and (mixture.dim() == 1 or (mixture.dim() == 3 and mixture.shape[1] == 1))
        if alone:
            first = mixture.reshape(-1, mixture.shape[-1]) if mixture.dim() == 3 else mixture.unsqueeze(0)
            batch = torch.zeros(len(first), n_channels, first.shape[-1], dtype=torch.float32)
            batch[:, 0] = first
            single = mixture.dim() == 1
        else:
            single = mixture.dim() == (1 if n_channels == 1 else 2)
            batch = mixture.unsqueeze(0) if single else mixture
        out = self(batch.to(self.device, torch.float32)).cpu()
        if alone:
            out = out[:, :, 0]
        self.train(was_training)
        return out[0] if single else out

    def _step(self, sources: Tensor, stage: str) -> tuple[Tensor, Tensor]:
        mixture = sources.sum(dim=1)
        estimates = self(mixture)
        shape = sources.shape
        if sources.dim() == 4:
            # Components side by side along time: one score, and one output order, for the whole station.
            estimates, sources = estimates.flatten(2), sources.flatten(2)
            mixture = mixture.flatten(1)
        loss, _, _ = self.criterion(estimates, sources, mixture)
        sync = stage != "train"
        self.log(f"{stage}/loss", loss, prog_bar=True, on_step=stage == "train", on_epoch=True, sync_dist=sync)
        if stage != "train":
            _, aligned, score = self.metric(estimates, sources, mixture)
            # Improvement over doing nothing, i.e. using the mixture as the estimate of every source.
            baseline = si_sdr(mixture.unsqueeze(1).expand_as(sources), sources)
            # An absent source has no ratio to improve; doing nothing scores 0 dB on the silence scale.
            baseline = torch.where(sources.pow(2).sum(-1) <= 1e-12, torch.zeros_like(baseline), baseline).mean(-1)
            self.log(f"{stage}/si_sdr", score.mean(), prog_bar=True, sync_dist=True)
            self.log(f"{stage}/si_sdr_improvement", (score - baseline).mean(), sync_dist=True)
            return loss, aligned.reshape(shape)
        return loss, estimates.reshape(shape)

    def training_step(self, batch: Tensor, batch_idx: int) -> Tensor:
        return self._step(batch, "train")[0]

    def validation_step(self, batch: Tensor, batch_idx: int) -> Tensor:
        loss, aligned = self._step(batch, "val")
        every = self.hparams.plot_every_n_epochs
        if batch_idx == 0 and every > 0 and self.current_epoch % every == 0:
            self._log_figure(batch[0], aligned[0])
        return loss

    def test_step(self, batch: Tensor, batch_idx: int) -> Tensor:
        return self._step(batch, "test")[0]

    def _log_figure(self, sources: Tensor, estimates: Tensor) -> None:
        experiment = getattr(self.logger, "experiment", None)
        if self.trainer.sanity_checking or not hasattr(experiment, "add_figure"):
            return
        if sources.dim() == 3:  # several components: show the first one
            sources, estimates = sources[:, 0], estimates[:, 0]
        figure = plot_separation(sources, estimates, self.hparams.sampling_rate)
        experiment.add_figure("val/separation", figure, self.global_step, close=True)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=self.hparams.lr_gamma)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
