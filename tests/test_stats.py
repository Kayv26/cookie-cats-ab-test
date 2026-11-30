"""Validate the statistics toolkit.

Two kinds of tests:
  1. Agreement with reference implementations (statsmodels / scipy).
  2. Simulation checks that the methods behave as advertised: ~5% false positives
     when there is no effect (A/A test), ~80% power at the planned sample size,
     ~95% CI coverage.

    python -m pytest -q
"""
import numpy as np
import pytest
from statsmodels.stats.proportion import proportions_ztest

from abtest import stats as s


# --- agreement with reference implementations ------------------------------------
def test_ztest_matches_statsmodels():
    r = s.two_proportion_test(8502, 44700, 8279, 45489)
    z_ref, p_ref = proportions_ztest([8279, 8502], [45489, 44700])
    assert r["z"] == pytest.approx(z_ref, rel=1e-9)
    assert r["p_value"] == pytest.approx(p_ref, rel=1e-9)


def test_ci_contains_point_estimate_and_lift_sign_matches():
    r = s.two_proportion_test(100, 1000, 120, 1000)
    assert r["ci_low"] < r["diff"] < r["ci_high"]
    assert r["rel_ci_low"] < r["rel_lift"] < r["rel_ci_high"]
    assert np.sign(r["diff"]) == np.sign(r["rel_lift"])


def test_srm_flags_imbalance_but_not_balance():
    assert not s.srm_test([50_000, 50_000])["flag_at_0.05"]
    assert s.srm_test([49_000, 51_000])["flag_at_0.001"]
    # uneven planned split is respected
    assert not s.srm_test([30_000, 70_000], expected_ratio=[0.3, 0.7])["flag_at_0.05"]


def test_sample_size_and_mde_are_inverse():
    n = s.sample_size_per_arm(0.19, 0.01)
    mde = s.mde_for_sample(0.19, n)
    assert mde == pytest.approx(0.01, rel=0.03)


def test_holm_is_monotone_and_never_below_raw():
    out = s.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert all(v["p_adj"] >= v["p_raw"] for v in out.values())
    assert out["a"]["p_adj"] == pytest.approx(0.03)
    assert out["c"]["p_adj"] == pytest.approx(0.06)
    assert out["b"]["p_adj"] == pytest.approx(0.06)   # step-down keeps monotonicity


def test_bayesian_symmetry():
    r = s.bayesian_proportions(500, 1000, 500, 1000)
    assert r["p_b_better"] == pytest.approx(0.5, abs=0.01)


# --- simulation checks ------------------------------------------------------------------
def test_aa_false_positive_rate_is_about_5_percent():
    rng = np.random.default_rng(0)
    n, p, sims = 20_000, 0.19, 4_000
    xa = rng.binomial(n, p, sims)
    xb = rng.binomial(n, p, sims)
    pvals = np.array([s.two_proportion_test(a, n, b, n)["p_value"] for a, b in zip(xa, xb)])
    fpr = (pvals < 0.05).mean()
    assert 0.04 < fpr < 0.06, fpr


def test_power_at_planned_sample_size_is_about_80_percent():
    rng = np.random.default_rng(1)
    p, mde, sims = 0.19, 0.01, 3_000
    n = s.sample_size_per_arm(p, mde)
    xa = rng.binomial(n, p, sims)
    xb = rng.binomial(n, p + mde, sims)
    pvals = np.array([s.two_proportion_test(a, n, b, n)["p_value"] for a, b in zip(xa, xb)])
    assert 0.77 < (pvals < 0.05).mean() < 0.83


def test_wald_ci_coverage_is_about_95_percent():
    rng = np.random.default_rng(2)
    n, pa, pb, sims = 10_000, 0.45, 0.44, 4_000
    xa = rng.binomial(n, pa, sims)
    xb = rng.binomial(n, pb, sims)
    covered = [(r := s.two_proportion_test(a, n, b, n))["ci_low"] <= pb - pa <= r["ci_high"]
               for a, b in zip(xa, xb)]
    assert 0.94 < np.mean(covered) < 0.96


def test_achieved_power_matches_simulation():
    rng = np.random.default_rng(3)
    n, p, d, sims = 15_000, 0.2, 0.012, 3_000
    analytic = s.achieved_power(p, d, n, n)
    pvals = [s.two_proportion_test(rng.binomial(n, p), n, rng.binomial(n, p + d), n)["p_value"]
             for _ in range(sims)]
    assert np.mean(np.array(pvals) < 0.05) == pytest.approx(analytic, abs=0.03)
