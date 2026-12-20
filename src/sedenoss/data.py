"""Synthetic-mixture datasets for seismic denoising and source separation.

Training examples are built on the fly by summing individually recorded
traces, so the clean sources are known exactly:

* ``mode="denoise"``: source 0 is an earthquake trace, source 1 is a noise
  trace, mixed at a random signal-to-noise ratio.
* ``mode="separate"``: every source is drawn at random from the earthquake
  and noise pools, so the network learns to split any two overlapping signals.
* ``mode="mixed"``: source 0 is always an earthquake; every other source is
  noise with probability ``noise_fraction`` and another earthquake otherwise.
  One network then has to handle both cases without being told which it is.
* ``mode="aftershock"``: three sources, ``[earthquake, weaker earthquake, noise]``.
  The second earthquake is up to tens of dB below the first, and the noise is set
  relative to the *weaker* one, so the small event is hidden by the large event
  and not by the noise. This is the situation after a large earthquake.
"""

from __future__ import annotations

import os
from pathlib import Path

import lightning as L
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
from torch.utils.data import DataLoader, Dataset

__all__ = ["MixtureDataset", "SeismicDataModule", "load_traces", "split_indices"]


def load_traces(path: str | Path, channel: int | None = 0) -> np.ndarray:
    """Load traces as a float32 array ``[n_traces, n_samples]``.

    Supports ``.npy`` (``[n, t]`` or ``[n, channels, t]``) and netCDF ``.nc``
    files holding one variable shaped ``[index, channel, data]`` (the format of
    ``sample_data/``). ``channel`` selects the component of multi-component data;
    ``None`` keeps all of them and returns ``[n_traces, channels, n_samples]``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"data file not found: {path}")
    if path.suffix == ".npy":
        array = np.load(path, mmap_mode="r")
    elif path.suffix == ".nc":
        import xarray

        with xarray.open_dataset(path) as ds:
            names = list(ds.data_vars)
            if len(names) != 1:
                raise ValueError(f"{path} must contain exactly one data variable, found {names}")
            array = ds[names[0]].values
    else:
        raise ValueError(f"unsupported file type {path.suffix!r}; use .nc or .npy")

    if array.ndim == 3 and channel is not None:
        array = array[:, channel]
    if array.ndim != (3 if channel is None else 2):
        wanted = "[n_traces, channels, n_samples]" if channel is None else "[n_traces, n_samples]"
        raise ValueError(f"expected {wanted} data, got shape {array.shape} from {path}")
    array = np.ascontiguousarray(array, dtype=np.float32)
    flat = array.reshape(len(array), -1)
    keep = np.isfinite(flat).all(axis=1) & (np.abs(flat).max(axis=1) > 0)
    return array[keep]


def split_indices(n: int, fractions: tuple[float, float, float], seed: int) -> tuple[np.ndarray, ...]:
    """Deterministic train/val/test split of ``range(n)``; every split gets at least one item."""
    if n < 3:
        raise ValueError(f"need at least 3 traces to make train/val/test splits, got {n}")
    if abs(sum(fractions) - 1) > 1e-6 or min(fractions) <= 0:
        raise ValueError(f"split fractions must be positive and sum to 1, got {fractions}")
    order = np.random.default_rng(seed).permutation(n)
    n_val = max(1, round(n * fractions[1]))
    n_test = max(1, round(n * fractions[2]))
    n_train = n - n_val - n_test
    return order[:n_train], order[n_train : n_train + n_val], order[n_train + n_val :]


def cosine_taper(n_samples: int, fraction: float = 0.05) -> np.ndarray:
    """Window that is 1 in the middle with Hann-shaped ramps of ``fraction`` at each end."""
    ramp = min(int(fraction * n_samples), n_samples // 2)
    window = np.ones(n_samples, dtype=np.float32)
    if ramp > 0:
        edge = 0.5 * (1 - np.cos(np.pi * np.arange(ramp) / ramp))
        window[:ramp] = edge
        window[n_samples - ramp :] = edge[::-1]
    return window


def _random_filter(x: np.ndarray, rng: np.random.Generator, fs: float, kind: str, lo: float, hi: float) -> np.ndarray:
    nyquist = fs / 2
    cutoff = min(rng.uniform(lo, hi), 0.95 * nyquist)
    sos = butter(4, cutoff, btype=kind, fs=fs, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


class MixtureDataset(Dataset):
    """Builds ``[n_sources, n_samples]`` stacks of clean sources to be summed into mixtures.

    With three-component traces the stacks are ``[n_sources, 3, n_samples]``: every source keeps
    its own three components, and augmentation also turns the two horizontal components by a
    random angle, as if the wave had come from another direction.

    Args:
        signals: earthquake traces ``[n, t]`` or ``[n, 3, t]``.
        noise: noise traces ``[m, t]`` or ``[m, 3, t]``.
        mode: ``"denoise"``, ``"separate"``, ``"mixed"`` or ``"aftershock"`` (see module docstring).
        n_sources: number of sources; must be 2 in ``denoise`` mode.
        sampling_rate: sampling rate of the traces in Hz.
        snr_db: ``(low, high)`` range of the signal-to-noise ratio (power ratio
            of source 0 to source 1, in dB) in ``denoise`` mode, or of the level
            of every other source relative to source 0 in ``separate`` mode.
        noise_snr_db: in ``aftershock`` mode, ``(low, high)`` range of the level of the
            weaker earthquake above the noise, in dB; ``snr_db`` is then how far the
            weaker earthquake is below the stronger one.
        empty_fraction: probability that an earthquake source is absent (all zeros), so that some
            mixtures hold noise alone or one earthquake fewer. Noise sources are never absent.
        max_advance: earthquakes may also start up to this many seconds before the window, so that
            the onset is cut off (``max_delay`` moves them later instead).
        component_dropout: with three-component traces, the probability that some components are
            missing (all zeros) in a mixture, so that one model serves one- and three-component stations.
        noise_fraction: in ``separate`` mode, the probability that a source is
            drawn from the noise pool instead of the earthquake pool (``0`` gives
            mixtures of earthquakes only). In ``mixed`` mode the same, but source
            0 is always an earthquake.
        max_delay: earthquake traces are delayed by a random time of up to this
            many seconds (the start is zero-filled). Catalogue datasets often cut
            every trace with the P arrival at the same sample; without a delay,
            overlapping events would always start together.
        augment: apply random band-limiting and polarity flips.
        seed: if set, example ``i`` is always built the same way (use for
            validation and test). If ``None``, examples are random on every draw.
    """

    def __init__(
        self,
        signals: np.ndarray,
        noise: np.ndarray,
        mode: str = "denoise",
        n_sources: int = 2,
        sampling_rate: float = 30.0,
        snr_db: tuple[float, float] = (-5.0, 15.0),
        noise_fraction: float = 0.5,
        max_delay: float = 0.0,
        augment: bool = False,
        seed: int | None = None,
        noise_snr_db: tuple[float, float] = (0.0, 20.0),
        empty_fraction: float = 0.0,
        max_advance: float = 0.0,
        component_dropout: float = 0.0,
    ):
        if mode not in ("denoise", "separate", "mixed", "aftershock"):
            raise ValueError(f"mode must be 'denoise', 'separate', 'mixed' or 'aftershock', got {mode!r}")
        if mode == "aftershock" and n_sources != 3:
            raise ValueError("aftershock mode has exactly three sources: [earthquake, weaker earthquake, noise]")
        if mode == "denoise" and n_sources != 2:
            raise ValueError("denoise mode separates exactly two sources: [earthquake, noise]")
        if signals.shape[1:] != noise.shape[1:]:
            raise ValueError(f"signal and noise shapes differ: {signals.shape[1:]} vs {noise.shape[1:]}")
        if len(signals) == 0 or len(noise) == 0:
            raise ValueError("signals and noise must both be non-empty")
        self.signals = signals
        self.noise = noise
        self.mode = mode
        self.n_sources = n_sources
        self.sampling_rate = float(sampling_rate)
        self.snr_db = snr_db
        self.noise_fraction = noise_fraction
        self.noise_snr_db = noise_snr_db
        self.empty_fraction = empty_fraction
        self.max_advance = max_advance
        self.component_dropout = component_dropout
        self.max_delay = max_delay
        self.augment = augment
        self.seed = seed
        self.taper = cosine_taper(signals.shape[-1])
        self._epoch_rng: np.random.Generator | None = None
        self._rng_pid: int | None = None

    def __len__(self) -> int:
        return len(self.signals)

    def _rng(self, idx: int) -> np.random.Generator:
        if self.seed is not None:
            return np.random.default_rng([self.seed, idx])
        if self._epoch_rng is None or self._rng_pid != os.getpid():
            # Created inside each DataLoader worker process, seeded from torch's
            # per-worker seed, so workers do not produce identical examples.
            self._rng_pid = os.getpid()
            self._epoch_rng = np.random.default_rng(int(torch.randint(0, 2**63 - 1, (1,)).item()))
        return self._epoch_rng

    def _prepare(self, trace: np.ndarray, rng: np.random.Generator, delay: bool = False) -> np.ndarray:
        trace = (trace - trace.mean(axis=-1, keepdims=True)) * self.taper
        if delay and (self.max_delay > 0 or self.max_advance > 0):
            shift = int(rng.uniform(-self.max_advance, self.max_delay) * self.sampling_rate)
            shift = max(min(shift, trace.shape[-1] - 1), 1 - trace.shape[-1])
            gap = np.zeros((*trace.shape[:-1], abs(shift)), dtype=trace.dtype)
            if shift > 0:
                trace = np.concatenate([gap, trace[..., :-shift]], axis=-1)
            elif shift < 0:  # the record starts after the onset, as a window cut from a live stream does
                trace = np.concatenate([trace[..., -shift:], gap], axis=-1)
        if self.augment:
            fs = self.sampling_rate
            if rng.random() < 0.5:
                trace = _random_filter(trace, rng, fs, "highpass", fs / 60, fs / 20)
            if rng.random() < 0.5:
                trace = _random_filter(trace, rng, fs, "lowpass", fs / 3, 0.47 * fs)
            if rng.random() < 0.5:
                trace = -trace
            if trace.ndim == 2 and trace.shape[0] == 3:  # vertical first, then the two horizontals
                angle = rng.uniform(0, 2 * np.pi)
                c, s = np.float32(np.cos(angle)), np.float32(np.sin(angle))
                trace = np.stack([trace[0], c * trace[1] - s * trace[2], s * trace[1] + c * trace[2]])
            trace = trace * self.taper
        rms = float(np.sqrt(np.mean(trace**2)))
        return trace / max(rms, 1e-12)

    def __getitem__(self, idx: int) -> torch.Tensor:
        rng = self._rng(idx)
        sources, absent = [], []
        below = 0.0  # level of the latest source below source 0, in dB
        for k in range(self.n_sources):
            if self.mode == "denoise":
                pool = self.signals if k == 0 else self.noise
                trace = pool[idx] if k == 0 else pool[rng.integers(len(pool))]
            elif self.mode == "aftershock":
                pool = self.noise if k == 2 else self.signals
                trace = pool[rng.integers(len(pool))]
            else:
                first_event = self.mode == "mixed" and k == 0
                pool = self.noise if not first_event and rng.random() < self.noise_fraction else self.signals
                trace = pool[rng.integers(len(pool))]
            trace = self._prepare(np.asarray(trace, dtype=np.float32), rng, delay=pool is self.signals)
            if k > 0:  # every source has unit RMS here, so this sets the level exactly
                if self.mode == "aftershock" and k == 2:
                    below = below + rng.uniform(*self.noise_snr_db)  # relative to the weaker earthquake
                else:
                    below = rng.uniform(*self.snr_db)
                trace = trace * 10 ** (-below / 20)
            sources.append(trace)
            # An earthquake may be absent, so the model also learns records with nothing to find.
            absent.append(self.empty_fraction > 0 and pool is self.signals and rng.random() < self.empty_fraction)
        if all(absent):  # keep one source so the mixture is never empty
            absent[-1] = False
        stack = np.stack([np.zeros_like(s) if gone else s for s, gone in zip(sources, absent, strict=True)]).astype(
            np.float32
        )
        if stack.ndim == 3 and self.component_dropout > 0 and rng.random() < self.component_dropout:
            # A station with fewer working components: usually the vertical alone, else any one or two.
            keep = np.zeros(stack.shape[1], dtype=bool)
            if rng.random() < 0.5:
                keep[0] = True
            else:
                keep[rng.choice(stack.shape[1], size=rng.integers(1, stack.shape[1]), replace=False)] = True
            stack[:, ~keep] = 0.0
        stack /= max(float(np.abs(stack.sum(axis=0)).max()), 1e-12)  # mixture peaks at 1
        return torch.from_numpy(stack)


class SeismicDataModule(L.LightningDataModule):
    """Loads earthquake and noise traces and serves synthetic mixtures.

    Args:
        data_path: file with earthquake traces (``.nc`` or ``.npy``).
        noise_path: file with noise traces (``.nc`` or ``.npy``).
        mode: ``"denoise"`` (earthquake vs noise), ``"separate"`` (any two signals),
            ``"mixed"`` (an earthquake plus either noise or a second earthquake) or
            ``"aftershock"`` (a strong earthquake, a weaker one and noise).
        n_sources: number of sources in each mixture.
        sampling_rate: sampling rate of the traces in Hz.
        channel: component to use when files hold multi-component traces; ``null`` keeps all
            components, for a model with ``n_channels`` set to their number.
        batch_size: batch size.
        num_workers: DataLoader worker processes.
        snr_db_min: lower end of the mixing signal-to-noise range, in dB.
        snr_db_max: upper end of the mixing signal-to-noise range, in dB.
        noise_fraction: in ``separate`` mode, probability that a source is noise
            rather than an earthquake.
        max_delay: delay earthquake traces by a random time of up to this many seconds.
        augment: random filtering and polarity flips on the training split.
        val_fraction: fraction of traces held out for validation.
        test_fraction: fraction of traces held out for testing.
        split_seed: seed of the train/val/test split and of the fixed val/test mixtures.
    """

    def __init__(
        self,
        data_path: str = "sample_data/sample_data.nc",
        noise_path: str = "sample_data/sample_noise.nc",
        mode: str = "denoise",
        n_sources: int = 2,
        sampling_rate: float = 30.0,
        channel: int | None = 0,
        batch_size: int = 32,
        num_workers: int = 0,
        snr_db_min: float = -5.0,
        snr_db_max: float = 15.0,
        noise_fraction: float = 0.5,
        max_delay: float = 0.0,
        noise_snr_db_min: float = 0.0,
        noise_snr_db_max: float = 20.0,
        empty_fraction: float = 0.0,
        max_advance: float = 0.0,
        component_dropout: float = 0.0,
        augment: bool = True,
        val_fraction: float = 0.05,
        test_fraction: float = 0.05,
        split_seed: int = 0,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.datasets: dict[str, MixtureDataset] = {}

    def setup(self, stage: str | None = None) -> None:
        if self.datasets:
            return
        hp = self.hparams
        signals = load_traces(hp.data_path, hp.channel)
        noise = load_traces(hp.noise_path, hp.channel)
        fractions = (1 - hp.val_fraction - hp.test_fraction, hp.val_fraction, hp.test_fraction)
        signal_splits = split_indices(len(signals), fractions, hp.split_seed)
        noise_splits = split_indices(len(noise), fractions, hp.split_seed + 1)
        for i, name in enumerate(("train", "val", "test")):
            self.datasets[name] = MixtureDataset(
                signals[np.sort(signal_splits[i])],
                noise[np.sort(noise_splits[i])],
                mode=hp.mode,
                n_sources=hp.n_sources,
                sampling_rate=hp.sampling_rate,
                snr_db=(hp.snr_db_min, hp.snr_db_max),
                noise_fraction=hp.noise_fraction,
                noise_snr_db=(hp.noise_snr_db_min, hp.noise_snr_db_max),
                max_delay=hp.max_delay,
                empty_fraction=hp.empty_fraction,
                max_advance=hp.max_advance,
                component_dropout=hp.component_dropout,
                augment=hp.augment and name == "train",
                seed=None if name == "train" else hp.split_seed + i,
            )

    def _loader(self, name: str) -> DataLoader:
        train = name == "train"
        workers = self.hparams.num_workers
        return DataLoader(
            self.datasets[name],
            batch_size=self.hparams.batch_size,
            shuffle=train,
            drop_last=train and len(self.datasets[name]) > self.hparams.batch_size,
            num_workers=workers,
            persistent_workers=workers > 0,
            pin_memory=torch.cuda.is_available(),
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader("train")

    def val_dataloader(self) -> DataLoader:
        return self._loader("val")

    def test_dataloader(self) -> DataLoader:
        return self._loader("test")
