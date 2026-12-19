import pytest
import torch

from sedenoss.tfnet import TFSeparator, _rotate


def small(**kwargs):
    defaults = dict(n_fft=32, hop_length=8, feature_dim=16, hidden_dim=32, n_layers=2, n_heads=2)
    return TFSeparator(**{**defaults, **kwargs}).eval()


@pytest.mark.parametrize("length", [333, 1800, 6001])
@pytest.mark.parametrize("n_sources", [2, 3])
def test_output_shape(length, n_sources):
    out = small(n_sources=n_sources)(torch.randn(2, length))
    assert out.shape == (2, n_sources, length) and torch.isfinite(out).all()


def test_batch_independence_and_amplitude_equivariance():
    torch.manual_seed(0)
    model = small()
    a, b = torch.randn(1, 900), 30 * torch.randn(1, 900)
    assert torch.allclose(model(a), model(torch.cat([a, b]))[:1], atol=1e-5)
    assert torch.allclose(model(1e-9 * a), 1e-9 * model(a), rtol=1e-3, atol=1e-15)
    assert torch.isfinite(model(torch.zeros(1, 900))).all()


def test_rotary_embedding_preserves_norm_and_encodes_relative_position():
    torch.manual_seed(0)
    q = torch.randn(1, 1, 8).expand(1, 12, 8)
    r = _rotate(q)
    assert torch.allclose(r.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    scores = r @ r.transpose(-1, -2)
    assert torch.allclose(scores[0, 2, 5], scores[0, 6, 9], atol=1e-4)  # depends only on the offset


def test_gradients_reach_every_parameter():
    model = small().train()
    model(torch.randn(2, 500)).pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_invalid_arguments():
    with pytest.raises(ValueError):
        TFSeparator(n_fft=32, hop_length=24)
    with pytest.raises(ValueError):
        TFSeparator(feature_dim=30, n_heads=4)


@pytest.mark.parametrize("n_sources", [2, 3])
def test_slot_streams(n_sources):
    torch.manual_seed(0)
    model = small(n_sources=n_sources, n_layers=3, n_slot_layers=2)
    a, b = torch.randn(1, 700), 5 * torch.randn(1, 700)
    out = model(a)
    assert out.shape == (1, n_sources, 700)
    assert torch.allclose(out, model(torch.cat([a, b]))[:1], atol=1e-5)
    assert not torch.allclose(out[:, 0], out[:, 1], atol=1e-4)  # the slot embedding tells streams apart
    model.train()
    model(a).pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_positions_restart_in_every_stream():
    q = torch.randn(1, 1, 8).expand(1, 10, 8)
    r = _rotate(q, n_streams=2)
    assert torch.allclose(r[:, :5], r[:, 5:], atol=1e-6)


@pytest.mark.parametrize("n_slot_layers", [0, 2])
def test_mixture_consistency_makes_estimates_sum_to_input(n_slot_layers):
    torch.manual_seed(0)
    x = 7 * torch.randn(2, 900)
    free = small(n_slot_layers=n_slot_layers)(x)
    assert not torch.allclose(free.sum(1), x, atol=1e-2)
    exact = small(n_slot_layers=n_slot_layers, mixture_consistency=True)(x)
    assert torch.allclose(exact.sum(1), x, atol=1e-4)


def test_invalid_slot_layers():
    with pytest.raises(ValueError):
        small(n_slot_layers=5)
