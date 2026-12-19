"""The aftershock-decay fit must recover a delay it was given, and must not invent one."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
omori = pytest.importorskip("omori")


def exposure(start: float, events: int) -> list[dict]:
    edges = np.arange(start, omori.HORIZON, 5.0)
    return [dict(t=np.full(events, start + 1.0), w=np.ones(events), lo=edges[:-1], hi=edges[1:])]


def test_integral_matches_numerical_integration():
    for p in (0.8, 1.0, 1.3):
        t = np.linspace(10.0, 500.0, 200001)
        numeric = (((t + 30.0) ** -p)[:-1] * np.diff(t)).sum()
        assert omori.integral(np.array([10.0]), np.array([500.0]), 30.0, p)[0] == pytest.approx(numeric, rel=1e-3)


def test_a_real_delay_is_recovered():
    rng = np.random.default_rng(0)
    fit = omori.fit_omori(omori.simulate(exposure(10.0, 4000), 300.0, 1.1, rng))
    assert 150 < fit["c"] < 600
    assert fit["c_low"] is not None and fit["c_low"] > 50
    assert abs(fit["p"] - 1.1) < 0.1


def test_no_delay_gives_an_interval_that_reaches_zero():
    rng = np.random.default_rng(1)
    fit = omori.fit_omori(omori.simulate(exposure(10.0, 4000), 0.1, 1.1, rng))
    assert fit["c_low"] is None
    assert fit["c_high"] is not None and fit["c_high"] < 30


def test_late_exposure_cannot_rule_out_a_short_delay():
    rng = np.random.default_rng(2)
    fit = omori.fit_omori(omori.simulate(exposure(600.0, 1500), 0.1, 1.1, rng))
    assert fit["c_low"] is None
    assert fit["c_high"] is None or fit["c_high"] > 30
