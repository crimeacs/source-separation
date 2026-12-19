from pathlib import Path

import lightning as L
import torch

from sedenoss import Separator
from sedenoss.cli import main
from sedenoss.data import SeismicDataModule
from sedenoss.utils import plot_separation

SAMPLE = Path(__file__).parent.parent / "sample_data"
TINY = dict(enc_dim=16, feature_dim=16, hidden_dim=8, n_layers=1, chunk_size=50)


def datamodule(**kwargs):
    return SeismicDataModule(str(SAMPLE / "sample_data.nc"), str(SAMPLE / "sample_noise.nc"), batch_size=8, **kwargs)


def test_training_reduces_loss_and_checkpoint_roundtrips(tmp_path):
    L.seed_everything(0)
    model = Separator(**TINY, lr=3e-3)
    dm = datamodule()
    trainer = L.Trainer(
        max_epochs=6, accelerator="cpu", default_root_dir=tmp_path, enable_progress_bar=False, log_every_n_steps=1
    )
    before = trainer.validate(model, dm, verbose=False)[0]["val/si_sdr"]
    trainer.fit(model, dm)
    after = trainer.validate(model, dm, verbose=False)[0]
    assert after["val/si_sdr"] > before + 1.0
    assert "val/si_sdr_improvement" in after
    assert (
        trainer.test(model, dm, verbose=False)[0]["test/si_sdr"]
        == trainer.test(model, dm, verbose=False)[0]["test/si_sdr"]
    )

    reloaded = Separator.load_from_checkpoint(trainer.checkpoint_callback.best_model_path, map_location="cpu")
    x = torch.randn(1800)
    assert torch.allclose(model.separate(x), reloaded.separate(x), atol=1e-6)
    assert model.separate(x).shape == (2, 1800)
    assert list(tmp_path.rglob("events.out.tfevents.*")), "figures and scalars should be logged to TensorBoard"


def test_cli_fast_dev_run_all_modes(tmp_path):
    common = [
        f"--data.data_path={SAMPLE / 'sample_data.nc'}",
        f"--data.noise_path={SAMPLE / 'sample_noise.nc'}",
        "--data.batch_size=4",
        "--trainer.fast_dev_run=true",
        "--trainer.accelerator=cpu",
        f"--trainer.default_root_dir={tmp_path}",
        *[f"--model.{k}={v}" for k, v in TINY.items()],
    ]
    main(["fit", *common])
    main(["fit", *common, "--data.mode=separate", "--data.n_sources=3"])
    main(["fit", *common, "--model.permutation_invariant=false", "--model.loss=snr"])
    main(["fit", *common, "--model.arch=tf", "--model.n_fft=32", "--model.hop_length=8", "--model.n_heads=2"])
    main(["fit", *common, "--data.mode=separate", "--data.noise_fraction=0"])


def test_shipped_configs_parse(tmp_path):
    configs = sorted((Path(__file__).parent.parent / "configs").glob("*.yaml"))
    assert configs
    for config in configs:
        main(
            [
                "fit",
                f"--config={config}",
                "--trainer.fast_dev_run=true",
                "--trainer.accelerator=cpu",
                f"--trainer.default_root_dir={tmp_path}",
                "--data.batch_size=2",
                "--model.n_layers=1",
                "--model.hidden_dim=8",
                "--model.feature_dim=16",
                "--model.enc_dim=16",
                f"--data.data_path={SAMPLE / 'sample_data.nc'}",
                f"--data.noise_path={SAMPLE / 'sample_noise.nc'}",
            ]
        )


def test_plot_separation():
    figure = plot_separation(torch.randn(2, 300), torch.randn(2, 300), sampling_rate=30.0)
    assert len(figure.axes) == 4


def test_three_component_training_step_and_inference(tmp_path):
    import numpy as np
    from torch.utils.data import DataLoader

    from sedenoss.data import MixtureDataset

    rng = np.random.default_rng(0)
    traces = rng.normal(size=(8, 3, 300)).astype(np.float32)
    dataset = MixtureDataset(traces, traces, mode="aftershock", n_sources=3, sampling_rate=100.0, seed=0)
    module = Separator(
        n_sources=3,
        n_channels=3,
        enc_dim=16,
        feature_dim=16,
        hidden_dim=8,
        chunk_size=20,
        loss="snr",
        plot_every_n_epochs=0,
    )
    trainer = L.Trainer(
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        accelerator="cpu",
    )
    trainer.fit(module, DataLoader(dataset, batch_size=4), DataLoader(dataset, batch_size=4))
    assert "val/si_sdr_improvement" in trainer.callback_metrics
    assert module.separate(torch.randn(3, 300)).shape == (3, 3, 300)
    assert module.separate(torch.randn(2, 3, 300)).shape == (2, 3, 3, 300)


def test_three_component_model_takes_one_component_alone():
    module = Separator(
        n_sources=3, n_channels=3, enc_dim=16, feature_dim=16, hidden_dim=8, chunk_size=20, fixed_last_sources=1
    )
    record = torch.randn(300)
    out = module.separate(record)
    assert out.shape == (3, 300)
    padded = torch.zeros(3, 300)
    padded[0] = record
    assert torch.allclose(out, module.separate(padded)[:, 0])
    assert module.separate(torch.randn(2, 1, 300)).shape == (2, 3, 300)
