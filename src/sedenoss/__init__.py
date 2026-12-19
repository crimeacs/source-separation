"""SEDENOSS: separating and denoising seismic signals with a dual-path RNN."""

from sedenoss.loss import PITLoss, si_sdr, snr
from sedenoss.models import DPRNNTasNet
from sedenoss.tfnet import TFSeparator

__version__ = "1.0.0"
__all__ = ["DPRNNTasNet", "PITLoss", "Separator", "SeismicDataModule", "TFSeparator", "si_sdr", "snr"]


def __getattr__(name: str):
    # Lightning is only imported when the training classes are actually used,
    # so `import sedenoss` stays light for inference with the bare nn.Module.
    if name == "Separator":
        from sedenoss.module import Separator

        return Separator
    if name == "SeismicDataModule":
        from sedenoss.data import SeismicDataModule

        return SeismicDataModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
