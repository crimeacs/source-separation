import pytest
import torch

from sedenoss.models import DPRNNTasNet, overlap_add, segment


def small(**kwargs):
    defaults = dict(enc_dim=16, feature_dim=16, hidden_dim=8, n_layers=2, chunk_size=20)
    return DPRNNTasNet(**{**defaults, **kwargs}).eval()


@pytest.mark.parametrize("length", [1, 7, 50, 199, 200, 1801])
@pytest.mark.parametrize("chunk", [2, 20, 200])
def test_segment_overlap_add_roundtrip(length, chunk):
    x = torch.randn(2, 3, length)
    chunks, rest = segment(x, chunk)
    assert chunks.shape[2] == chunk
    assert torch.allclose(overlap_add(chunks, rest), 2 * x, atol=1e-6)


@pytest.mark.parametrize("window", [2, 4, 16])
@pytest.mark.parametrize("length", [1800, 1801, 333])
@pytest.mark.parametrize("n_sources", [2, 3])
def test_output_shape(window, length, n_sources):
    model = small(window=window, n_sources=n_sources)
    out = model(torch.randn(2, length))
    assert out.shape == (2, n_sources, length)
    assert torch.isfinite(out).all()


def test_prediction_is_independent_of_batch_composition():
    # Regression: the mask temperature and the input normalisation used
    # whole-batch statistics, so a trace's output changed with its neighbours.
    torch.manual_seed(0)
    model = small()
    a, b = torch.randn(1, 600), 50 * torch.randn(1, 600)
    alone = model(a)
    together = model(torch.cat([a, b]))[:1]
    assert torch.allclose(alone, together, atol=1e-5)


def test_output_scales_with_input_amplitude():
    torch.manual_seed(0)
    model = small()
    x = torch.randn(2, 600)
    assert torch.allclose(model(1e-9 * x), 1e-9 * model(x), rtol=1e-3, atol=1e-15)
    assert torch.allclose(model(1e6 * x), 1e6 * model(x), rtol=1e-3)


def test_negative_only_and_silent_inputs_are_finite():
    # Regression: the mixture was divided by its signed maximum.
    model = small()
    assert torch.isfinite(model(-torch.rand(2, 400) - 1)).all()
    assert torch.isfinite(model(torch.zeros(2, 400))).all()


def test_gradients_reach_every_parameter():
    torch.manual_seed(0)
    model = small().train()
    model(torch.randn(2, 400)).pow(2).mean().backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not missing


def test_invalid_arguments():
    with pytest.raises(ValueError):
        DPRNNTasNet(window=3)
    with pytest.raises(ValueError):
        DPRNNTasNet(chunk_size=5)
    with pytest.raises(ValueError):
        small()(torch.randn(2, 3, 100))  # three components into a one-component model


def test_forward_does_not_print(capsys):
    small()(torch.randn(1, 200))
    assert capsys.readouterr().out == ""


def test_three_components_are_separated_together():
    model = DPRNNTasNet(n_sources=3, n_layers=1, enc_dim=16, feature_dim=16, hidden_dim=8, chunk_size=20, n_channels=3)
    mixture = torch.randn(2, 3, 501)
    out = model(mixture)
    assert out.shape == (2, 3, 3, 501)
    with pytest.raises(ValueError):
        model(torch.randn(2, 501))
    # One scale for the whole record: doubling the input doubles the output.
    assert torch.allclose(model(2 * mixture), 2 * out, rtol=1e-4, atol=1e-5)


def test_one_component_model_keeps_its_shapes():
    model = DPRNNTasNet(n_sources=2, n_layers=1, enc_dim=16, feature_dim=16, hidden_dim=8, chunk_size=20)
    assert model(torch.randn(2, 501)).shape == (2, 2, 501)
