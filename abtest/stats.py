"""Small, dependency-light statistics toolkit for A/B test analysis.

Every function returns plain dicts/floats so results can be serialised to JSON
and checked in tests. Conventions: group A = control, group B = treatment,
differences are always B - A.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

Z = stats.norm.ppf


# ---------------------------------------------------------------------------
# Sample Ratio Mismatch
# ---------------------------------------------------------------------------
def srm_test(counts: list[int], expected_ratio: list[float] | None = None) -> dict:
    """Chi-square goodness-of-fit test of observed group sizes vs the planned split.

    A low p-value means the randomisation or logging is broken, so the groups may
    not be comparable and *every* downstream metric is suspect.
    """
    counts = np.asarray(counts, dtype=float)
    ratio = np.full(len(counts), 1 / len(counts)) if expected_ratio is None else np.asarray(expected_ratio)
    expected = counts.sum() * ratio / ratio.sum()
    chi2, p = stats.chisquare(counts, expected)
    return {
        "counts": counts.astype(int).tolist(),
        "expected": expected.round(1).tolist(),
        "observed_share": (counts / counts.sum()).round(5).tolist(),
        "chi2": float(chi2),
        "p_value": float(p),
        "flag_at_0.05": bool(p < 0.05),
        "flag_at_0.001": bool(p < 0.001),   # threshold used by large experimentation platforms
    }


# ---------------------------------------------------------------------------
# Two-proportion comparison (binary metrics such as retention)
# ---------------------------------------------------------------------------
def two_proportion_test(x_a: int, n_a: int, x_b: int, n_b: int, alpha: float = 0.05) -> dict:
    """Pooled two-sided z-test for p_B - p_A, with an unpooled (Wald) CI.

    The pooled SE is correct under H0 (for the p-value); the unpooled SE is
    correct for estimating the size of the difference (for the CI).
    """
    p_a, p_b = x_a / n_a, x_b / n_b
    diff = p_b - p_a
    p_pool = (x_a + x_b) / (n_a + n_b)
    se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z = diff / se_pool
    p_value = 2 * stats.norm.sf(abs(z))
    se = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    zc = Z(1 - alpha / 2)
    # relative lift CI via the delta method on log(p_b / p_a)
    se_log = math.sqrt((1 - p_a) / (n_a * p_a) + (1 - p_b) / (n_b * p_b))
    rel = p_b / p_a
    return {
        "p_a": p_a, "p_b": p_b, "n_a": n_a, "n_b": n_b,
        "diff": diff, "ci_low": diff - zc * se, "ci_high": diff + zc * se,
        "rel_lift": rel - 1,
        "rel_ci_low": rel * math.exp(-zc * se_log) - 1,
        "rel_ci_high": rel * math.exp(zc * se_log) - 1,
        "z": z, "p_value": p_value,
    }


def bootstrap_proportion_diff(x_a: int, n_a: int, x_b: int, n_b: int, n_boot: int = 100_000,
                              alpha: float = 0.05, seed: int = 42) -> dict:
    """Percentile bootstrap CI for p_B - p_A.

    For a binary metric, resampling n users with replacement and counting successes
    is exactly a Binomial(n, p_hat) draw, so this is a full bootstrap at a fraction
    of the cost of resampling rows.
    """
    rng = np.random.default_rng(seed)
    a = rng.binomial(n_a, x_a / n_a, n_boot) / n_a
    b = rng.binomial(n_b, x_b / n_b, n_boot) / n_b
    d = b - a
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return {"ci_low": float(lo), "ci_high": float(hi), "p_b_worse": float((d < 0).mean()), "draws": d}


def bayesian_proportions(x_a: int, n_a: int, x_b: int, n_b: int, draws: int = 200_000,
                         prior: tuple[float, float] = (1.0, 1.0), seed: int = 7) -> dict:
    """Beta-Binomial model with a flat prior.

    Returns P(B > A) and the expected loss of choosing each arm, i.e. the expected
    drop in the metric if we pick that arm and it is actually the worse one.
    """
    rng = np.random.default_rng(seed)
    a = rng.beta(prior[0] + x_a, prior[1] + n_a - x_a, draws)
    b = rng.beta(prior[0] + x_b, prior[1] + n_b - x_b, draws)
    return {
        "p_b_better": float((b > a).mean()),
        "expected_loss_choose_b": float(np.maximum(a - b, 0).mean()),
        "expected_loss_choose_a": float(np.maximum(b - a, 0).mean()),
        "post_a": a, "post_b": b,
    }


# ---------------------------------------------------------------------------
# Continuous / skewed metrics (e.g. game rounds)
# ---------------------------------------------------------------------------
def mann_whitney(a: np.ndarray, b: np.ndarray) -> dict:
    """Rank-based test: robust to heavy tails and the extreme outliers in game rounds.

    Also returns the common-language effect size P(random B > random A), ties split.
    """
    res = stats.mannwhitneyu(b, a, alternative="two-sided")
    cles = res.statistic / (len(a) * len(b))
    return {"u": float(res.statistic), "p_value": float(res.pvalue), "p_b_greater_than_a": float(cles)}


def bootstrap_mean_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 5_000, alpha: float = 0.05,
                        seed: int = 42, stat=np.mean) -> dict:
    """Percentile bootstrap CI for stat(B) - stat(A), resampling users."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    out = np.empty(n_boot)
    for i in range(n_boot):
        out[i] = stat(rng.choice(b, len(b))) - stat(rng.choice(a, len(a)))
    lo, hi = np.quantile(out, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(stat(b) - stat(a)), "ci_low": float(lo), "ci_high": float(hi)}


# ---------------------------------------------------------------------------
# Power and sample size
# ---------------------------------------------------------------------------
def sample_size_per_arm(p_base: float, mde_abs: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Users per arm to detect an absolute change of `mde_abs` in a proportion (two-sided)."""
    p1, p2 = p_base, p_base + mde_abs
    p_bar = (p1 + p2) / 2
    num = (Z(1 - alpha / 2) * math.sqrt(2 * p_bar * (1 - p_bar))
           + Z(power) * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / mde_abs ** 2)


def mde_for_sample(p_base: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest absolute effect detectable with `n_per_arm` users per arm (normal approximation)."""
    return (Z(1 - alpha / 2) + Z(power)) * math.sqrt(2 * p_base * (1 - p_base) / n_per_arm)


def achieved_power(p_base: float, diff: float, n_a: int, n_b: int, alpha: float = 0.05) -> float:
    """Power of the two-sided z-test to detect a true difference `diff`."""
    se = math.sqrt(p_base * (1 - p_base) / n_a + (p_base + diff) * (1 - p_base - diff) / n_b)
    zc = Z(1 - alpha / 2)
    return float(stats.norm.sf(zc - abs(diff) / se) + stats.norm.cdf(-zc - abs(diff) / se))


# ---------------------------------------------------------------------------
# Multiple testing
# ---------------------------------------------------------------------------
def holm(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm-Bonferroni step-down adjustment (controls the family-wise error rate)."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running_max = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running_max, (m - i) * p))
        running_max = adj
        out[k] = {"p_raw": p, "p_adj": adj, "significant": adj < alpha}
    return out
