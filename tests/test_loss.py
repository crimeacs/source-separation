import pytest
import torch

from sedenoss.loss import PITLoss, pairwise_si_sdr, pit, reorder, si_sdr, snr


def test_si_sdr_is_scale_invariant_and_high_for_perfect_estimate():
    torch.manual_seed(0)
    target = torch.randn(3, 2, 400)
    assert (si_sdr(target, target) > 60).all()
    noisy = target + 0.1 * torch.randn_like(target)
    assert torch.allclose(si_sdr(noisy, target), si_sdr(5 * noisy, target), atol=1e-3)


def test_si_sdr_matches_known_value():
    torch.manual_seed(0)
    target = torch.randn(1, 20000)
    noise = torch.randn(1, 20000)
    noise -= (noise * target).sum() / (target * target).sum() * target  # orthogonal to target
    noise *= target.norm() / noise.norm() * 10 ** (-10 / 20)  # exactly 10 dB below
    assert si_sdr(target + noise, target).item() == pytest.approx(10.0, abs=0.05)
    assert snr(target + noise, target).item() == pytest.approx(10.0, abs=0.05)


def test_snr_penalises_scale_but_si_sdr_does_not():
    torch.manual_seed(0)
    target = torch.randn(1, 1000)
    assert snr(2 * target, target).item() == pytest.approx(0.0, abs=1e-3)
    assert si_sdr(2 * target, target).item() > 60


@pytest.mark.parametrize("n_sources", [2, 3, 4])
def test_pit_recovers_every_permutation(n_sources):
    # Regression: the original implementation applied the inverse permutation,
    # which is only correct for two sources.
    torch.manual_seed(n_sources)
    target = torch.randn(6, n_sources, 300)
    perms = torch.stack([torch.randperm(n_sources) for _ in range(6)])
    shuffled = reorder(target, perms)
    loss, aligned, score = PITLoss()(shuffled, target)
    assert torch.allclose(aligned, target)
    assert (score > 60).all()
    assert loss.item() < -60


def test_pit_perm_semantics():
    pairwise = torch.tensor([[[0.0, 10.0], [10.0, 0.0]]])  # estimate 0 matches target 1
    score, perm = pit(pairwise)
    assert perm.tolist() == [[1, 0]]
    assert score.item() == 10.0


def test_pairwise_orientation():
    torch.manual_seed(0)
    target = torch.randn(2, 3, 200)
    estimate = torch.randn(2, 3, 200)
    matrix = pairwise_si_sdr(estimate, target)
    assert matrix[1, 2, 0].item() == pytest.approx(si_sdr(estimate[1, 2], target[1, 0]).item(), abs=1e-4)


def test_fixed_order_loss_does_not_permute():
    torch.manual_seed(0)
    target = torch.randn(2, 2, 300)
    swapped = target.flip(1)
    loss, aligned, _ = PITLoss(permutation_invariant=False)(swapped, target)
    assert aligned is swapped
    assert loss.item() > 0


def test_loss_does_not_modify_inputs_and_is_differentiable():
    torch.manual_seed(0)
    target = torch.randn(2, 2, 300)
    estimate = torch.randn(2, 2, 300, requires_grad=True)
    before = estimate.detach().clone()
    loss, _, _ = PITLoss()(estimate, target)
    loss.backward()
    assert torch.equal(estimate.detach(), before)
    assert torch.isfinite(estimate.grad).all()


def test_finite_in_half_precision_and_for_silent_inputs():
    # Regression: eps=1e-32 underflowed to zero in float16 and gave inf/nan.
    target = torch.randn(2, 2, 300).half()
    assert torch.isfinite(PITLoss()(target.clone(), target)[0])
    silent = torch.zeros(1, 2, 300)
    for metric in ("si_sdr", "snr"):
        assert torch.isfinite(PITLoss(metric)(silent, silent)[0])
        assert torch.isfinite(PITLoss(metric)(torch.randn(1, 2, 300), silent)[0])


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        si_sdr(torch.randn(2, 100), torch.randn(2, 101))
