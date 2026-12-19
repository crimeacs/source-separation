from pathlib import Path

import numpy as np
import pytest
import torch

from sedenoss.data import MixtureDataset, SeismicDataModule, cosine_taper, load_traces, split_indices

SAMPLE = Path(__file__).parent.parent / "sample_data"


def pools(n=20, t=600, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, t)).astype(np.float32), rng.standard_normal((n + 3, t)).astype(np.float32)


def test_load_sample_data():
    traces = load_traces(SAMPLE / "sample_data.nc", channel=0)
    assert traces.shape == (100, 1800) and traces.dtype == np.float32
    with pytest.raises(FileNotFoundError):
        load_traces(SAMPLE / "missing.nc")


def test_load_npy_drops_bad_traces(tmp_path):
    array = np.random.default_rng(0).standard_normal((5, 3, 100)).astype(np.float32)
    array[1, 0, 3] = np.nan
    array[2, 0] = 0
    np.save(tmp_path / "x.npy", array)
    assert load_traces(tmp_path / "x.npy", channel=0).shape == (3, 100)
    assert load_traces(tmp_path / "x.npy", channel=1).shape == (5, 100)


def test_splits_are_disjoint_deterministic_and_complete():
    a = split_indices(100, (0.9, 0.05, 0.05), seed=1)
    b = split_indices(100, (0.9, 0.05, 0.05), seed=1)
    assert all((x == y).all() for x, y in zip(a, b, strict=True))
    assert sorted(np.concatenate(a)) == list(range(100))
    assert [len(x) for x in a] == [90, 5, 5]
    with pytest.raises(ValueError):
        split_indices(2, (0.9, 0.05, 0.05), seed=0)


def test_taper():
    w = cosine_taper(1800, 0.05)
    assert w[0] == 0 and w[900] == 1 and w.min() >= 0 and w.max() <= 1
    assert np.allclose(w, w[::-1], atol=1e-6)


def test_seeded_dataset_is_reproducible_and_train_is_random():
    signals, noise = pools()
    fixed = MixtureDataset(signals, noise, seed=3)
    assert torch.equal(fixed[4], fixed[4])
    random = MixtureDataset(signals, noise, augment=True)
    assert not torch.equal(random[4], random[4])


@pytest.mark.parametrize("mode,n_sources", [("denoise", 2), ("separate", 2), ("separate", 3)])
def test_item_shape_and_scale(mode, n_sources):
    signals, noise = pools()
    ds = MixtureDataset(signals, noise, mode=mode, n_sources=n_sources, augment=True, seed=0)
    item = ds[0]
    assert item.shape == (n_sources, 600) and item.dtype == torch.float32
    assert torch.isfinite(item).all()
    assert item.sum(0).abs().max().item() == pytest.approx(1.0, abs=1e-5)


def test_denoise_snr_is_exact():
    signals, noise = pools()
    ds = MixtureDataset(signals, noise, snr_db=(7.0, 7.0), seed=0)
    for i in range(5):
        eq, nz = ds[i]
        assert 10 * torch.log10(eq.pow(2).mean() / nz.pow(2).mean()).item() == pytest.approx(7.0, abs=1e-3)


def test_denoise_source_zero_is_the_indexed_earthquake():
    signals, noise = pools()
    ds = MixtureDataset(signals, noise, seed=0)
    expected = (signals[5] - signals[5].mean()) * ds.taper
    eq = ds[5][0].numpy()
    assert abs(np.corrcoef(eq, expected)[0, 1]) > 0.9999


def test_noise_pool_smaller_than_signal_pool():
    # Regression: the original test mode indexed noise[idx] and went out of range.
    signals, noise = pools()
    ds = MixtureDataset(signals, noise[:2], seed=0)
    assert all(torch.isfinite(ds[i]).all() for i in range(len(ds)))


def test_invalid_configuration():
    signals, noise = pools()
    with pytest.raises(ValueError):
        MixtureDataset(signals, noise, mode="denoise", n_sources=3)
    with pytest.raises(ValueError):
        MixtureDataset(signals, noise[:, :500])
    with pytest.raises(ValueError):
        MixtureDataset(signals, noise, mode="other")


def test_workers_produce_different_examples():
    signals, noise = pools(n=8)
    ds = MixtureDataset(signals, noise)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, num_workers=2)
    noises = [batch[0, 1] for batch in loader]
    assert len({tuple(n[:5].tolist()) for n in noises}) > 4


def test_datamodule_splits_do_not_leak():
    dm = SeismicDataModule(str(SAMPLE / "sample_data.nc"), str(SAMPLE / "sample_noise.nc"), batch_size=4)
    dm.setup()
    sizes = {k: len(v) for k, v in dm.datasets.items()}
    assert sizes == {"train": 90, "val": 5, "test": 5}
    keys = {k: {v.signals[i].tobytes() for i in range(len(v))} for k, v in dm.datasets.items()}
    assert not keys["train"] & keys["val"] and not keys["train"] & keys["test"] and not keys["val"] & keys["test"]
    assert next(iter(dm.val_dataloader())).shape == (4, 2, 1800)
    assert torch.equal(next(iter(dm.val_dataloader())), next(iter(dm.val_dataloader())))


def test_max_delay_shifts_earthquakes_only():
    signals, noise = pools(t=3000)
    signals[:, :1500] = 0  # onset in the middle of every trace
    ds = MixtureDataset(signals, noise, sampling_rate=100.0, max_delay=10.0, seed=0)
    quakes = [ds[i][0].numpy() for i in range(10)]
    onsets = [int(np.flatnonzero(np.abs(q) > 0.3 * np.abs(q).max())[0]) for q in quakes]
    assert min(onsets) >= 1500 and max(onsets) <= 2501 and len(set(onsets)) > 5
    assert all(np.count_nonzero(ds[i][1].numpy()[:100]) > 50 for i in range(10))  # noise is not delayed


def test_mixed_mode_always_has_an_earthquake_first_and_both_kinds_second():
    rng = np.random.default_rng(0)
    signals = rng.normal(size=(8, 400)).astype(np.float32)  # broadband stand-in for earthquakes
    noise = np.sin(2 * np.pi * np.arange(400) / 100 + rng.uniform(0, 6, (8, 1))).astype(np.float32)  # narrowband
    data = MixtureDataset(signals, noise, mode="mixed", noise_fraction=0.5, sampling_rate=100.0, seed=3)

    def narrowband(trace):
        spectrum = np.abs(np.fft.rfft(trace)) ** 2
        return spectrum[:8].sum() / spectrum.sum() > 0.9

    kinds = []
    for i in range(40):
        first, second = data[i].numpy()
        assert not narrowband(first)
        kinds.append(narrowband(second))
    assert 5 < sum(kinds) < 35


def test_aftershock_mode_orders_levels_event_weaker_event_noise():
    rng = np.random.default_rng(0)
    signals = rng.standard_normal((16, 400)).astype(np.float32)
    noise = rng.standard_normal((16, 400)).astype(np.float32)
    data = MixtureDataset(
        signals,
        noise,
        mode="aftershock",
        n_sources=3,
        sampling_rate=100.0,
        snr_db=(10.0, 30.0),
        noise_snr_db=(3.0, 20.0),
        seed=1,
    )
    for i in range(8):
        level = 10 * np.log10(data[i].pow(2).mean(-1).numpy())
        assert 10 - 0.5 <= level[0] - level[1] <= 30 + 0.5
        assert 3 - 0.5 <= level[1] - level[2] <= 20 + 0.5
    with pytest.raises(ValueError, match="three sources"):
        MixtureDataset(signals, noise, mode="aftershock", n_sources=2)


def test_three_component_traces_stay_together(tmp_path):
    rng = np.random.default_rng(0)
    np.save(tmp_path / "x.npy", rng.normal(size=(6, 3, 400)).astype(np.float32))
    traces = load_traces(tmp_path / "x.npy", channel=None)
    assert traces.shape == (6, 3, 400)
    dataset = MixtureDataset(
        traces, traces, mode="aftershock", n_sources=3, sampling_rate=100.0, max_delay=1.0, augment=True, seed=1
    )
    item = dataset[0]
    assert item.shape == (3, 3, 400)
    assert torch.isfinite(item).all()
    assert float(item.sum(0).abs().max()) == pytest.approx(1.0, rel=1e-5)
    assert torch.equal(item, dataset[0])


def test_empty_fraction_leaves_some_earthquakes_out():
    rng = np.random.default_rng(0)
    signals, noise = (rng.normal(size=(200, 300)).astype(np.float32) for _ in range(2))
    kwargs = dict(mode="aftershock", n_sources=3, sampling_rate=100.0, seed=3)
    plain = MixtureDataset(signals, noise, **kwargs)
    some = MixtureDataset(signals, noise, empty_fraction=0.3, **kwargs)
    stacks = torch.stack([some[i] for i in range(200)])
    absent = stacks.abs().amax(-1) == 0
    assert 0.15 < absent[:, :2].float().mean() < 0.45  # earthquakes are sometimes absent
    assert not absent[:, 2].any()  # the noise never is
    assert torch.allclose(stacks.sum(1).abs().amax(-1), torch.ones(200), atol=1e-5)
    # The default leaves existing fixed mixtures exactly as they were.
    assert torch.equal(plain[5], MixtureDataset(signals, noise, empty_fraction=0.0, **kwargs)[5])
    everything = MixtureDataset(signals, signals, mode="separate", empty_fraction=1.0, sampling_rate=100.0, seed=1)
    assert everything[0].abs().sum() > 0  # one source is always kept


def test_live_stream_windows_and_missing_components():
    rng = np.random.default_rng(0)
    traces = rng.normal(size=(120, 3, 400)).astype(np.float32)
    dataset = MixtureDataset(
        traces,
        traces,
        mode="aftershock",
        n_sources=3,
        sampling_rate=100.0,
        seed=2,
        max_delay=1.0,
        max_advance=1.0,
        component_dropout=0.5,
    )
    stacks = torch.stack([dataset[i] for i in range(120)])  # [n, sources, 3, T]
    missing = stacks.abs().amax(dim=(1, 3)) == 0  # [n, 3]
    assert 0.3 < missing.any(1).float().mean() < 0.7
    assert not missing.all(1).any()  # at least one component always remains
    assert torch.allclose(stacks.sum(1).abs().amax(dim=(1, 2)), torch.ones(120), atol=1e-5)
    # Earthquakes are moved both ways: some end in zeros (started early), some begin with zeros.
    quake = stacks[:, 0]
    energy = quake.abs().amax(1)  # [n, T]
    assert (energy[:, :20].amax(1) == 0).any() and (energy[:, -20:].amax(1) == 0).any()
