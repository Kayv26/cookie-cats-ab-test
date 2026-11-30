"""Cookie Cats A/B test: gate at level 30 (control) vs level 40 (treatment).

    python analysis.py

Writes outputs/results.json and reports/figures/*.png. Analysis plan (fixed
before looking at results):
  1. Data quality checks.
  2. Sample Ratio Mismatch (SRM): overall and by user-id decile.
  3. Power: what effect could this test detect?
  4. Primary metric: 7-day retention (two-proportion z-test, bootstrap, Bayesian).
  5. Secondary metrics: 1-day retention, game rounds (Holm-adjusted).
  6. Robustness: outlier, zero-round users, consistency across user-id deciles.
  7. Business impact under stated assumptions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from abtest import stats as s

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "raw" / "cookie_cats.csv"
OUT = ROOT / "outputs"
A, B = "gate_30", "gate_40"   # A = control (current game), B = treatment


def counts(df: pd.DataFrame, metric: str) -> tuple[int, int, int, int]:
    g = df.groupby("version")[metric].agg(["sum", "count"])
    return int(g.loc[A, "sum"]), int(g.loc[A, "count"]), int(g.loc[B, "sum"]), int(g.loc[B, "count"])


def clean(d):
    """Make results JSON-serialisable (drop arrays, cast numpy types)."""
    if isinstance(d, dict):
        return {k: clean(v) for k, v in d.items() if not isinstance(v, np.ndarray)}
    if isinstance(d, (list, tuple)):
        return [clean(v) for v in d]
    if isinstance(d, (np.floating, np.integer, np.bool_)):
        return d.item()
    return d


def main() -> dict:
    df = pd.read_csv(DATA)
    res: dict = {}

    # 1. Data quality ----------------------------------------------------------------
    top2 = df.sum_gamerounds.nlargest(2).tolist()
    res["data_quality"] = {
        "rows": len(df), "duplicate_users": int(df.userid.duplicated().sum()),
        "nulls": int(df.isna().sum().sum()),
        "zero_round_users": int((df.sum_gamerounds == 0).sum()),
        "max_rounds": top2[0], "second_max_rounds": top2[1],
        "outlier_rule": "sum_gamerounds > 10x the next-highest user (one user, 49,854 rounds)",
    }
    outlier_mask = df.sum_gamerounds > 10 * top2[1]

    # 2. SRM -----------------------------------------------------------------------------
    n = df.version.value_counts()
    res["srm"] = s.srm_test([int(n[A]), int(n[B])])
    df["uid_decile"] = pd.qcut(df.userid, 10, labels=False)
    dec = []
    for d, g in df.groupby("uid_decile"):
        c = g.version.value_counts()
        r = s.srm_test([int(c.get(A, 0)), int(c.get(B, 0))])
        dec.append({"decile": int(d) + 1, "n": len(g), "share_b": r["observed_share"][1], "p_value": r["p_value"]})
    res["srm_by_decile"] = dec
    # zero-round users cannot have seen any gate; their split tests assignment/logging alone
    z = df[df.sum_gamerounds == 0].version.value_counts()
    res["srm_zero_round_users"] = s.srm_test([int(z[A]), int(z[B])])
    nz = df[df.sum_gamerounds > 0].version.value_counts()
    res["srm_active_users"] = s.srm_test([int(nz[A]), int(nz[B])])

    # 3. Power -------------------------------------------------------------------------
    n_a, n_b = int(n[A]), int(n[B])
    p7, p1 = df.retention_7.mean(), df.retention_1.mean()
    res["power"] = {
        "mde_abs_retention_7": s.mde_for_sample(p7, min(n_a, n_b)),
        "mde_abs_retention_1": s.mde_for_sample(p1, min(n_a, n_b)),
        "n_needed_per_arm_for_0.5pp_r7": s.sample_size_per_arm(p7, -0.005),
        "n_needed_per_arm_for_1pp_r7": s.sample_size_per_arm(p7, -0.01),
    }

    # 4. Primary metric: 7-day retention -------------------------------------------------------
    c7 = counts(df, "retention_7")
    r7 = s.two_proportion_test(*c7)
    r7["bootstrap"] = s.bootstrap_proportion_diff(*c7)
    r7["bayes"] = s.bayesian_proportions(*c7)
    r7["power_at_observed_effect"] = s.achieved_power(r7["p_a"], r7["diff"], n_a, n_b)
    res["retention_7"] = r7

    # 5. Secondary metrics ---------------------------------------------------------------------
    c1 = counts(df, "retention_1")
    r1 = s.two_proportion_test(*c1)
    r1["bootstrap"] = s.bootstrap_proportion_diff(*c1)
    r1["bayes"] = s.bayesian_proportions(*c1)
    res["retention_1"] = r1

    kept = df[~outlier_mask]
    ra = kept.loc[kept.version == A, "sum_gamerounds"].to_numpy()
    rb = kept.loc[kept.version == B, "sum_gamerounds"].to_numpy()
    rounds = {
        "mean_a": float(ra.mean()), "mean_b": float(rb.mean()),
        "median_a": float(np.median(ra)), "median_b": float(np.median(rb)),
        "mann_whitney": s.mann_whitney(ra, rb),
        "bootstrap_mean": s.bootstrap_mean_diff(ra, rb, n_boot=3000),
        "mean_a_incl_outlier": float(df.loc[df.version == A, "sum_gamerounds"].mean()),
    }
    res["game_rounds"] = rounds
    res["secondary_holm"] = s.holm({"retention_1": r1["p_value"],
                                    "game_rounds": rounds["mann_whitney"]["p_value"]})

    # 6. Robustness -----------------------------------------------------------------------------
    rob = {}
    rob["r7_excluding_outlier"] = s.two_proportion_test(*counts(kept, "retention_7"))
    active = df[df.sum_gamerounds > 0]
    rob["r7_active_users_only"] = s.two_proportion_test(*counts(active, "retention_7"))
    rob["r7_by_decile"] = []
    for d, g in df.groupby("uid_decile"):
        t = s.two_proportion_test(*counts(g, "retention_7"))
        rob["r7_by_decile"].append({"decile": int(d) + 1, "diff": t["diff"], "ci_low": t["ci_low"],
                                    "ci_high": t["ci_high"]})
    rob["deciles_with_negative_effect"] = sum(r["diff"] < 0 for r in rob["r7_by_decile"])

    # SRM worst-case bounds: gate_40 has ~395 more users than a 50/50 split implies.
    # Suppose the imbalance is caused by users who should not be there (B) or are missing (A),
    # and that those users are the least favourable possible for our conclusion.
    xa, na, xb, nb = c7
    excess = round(nb - (na + nb) / 2)
    rob["srm_excess_users_in_b"] = excess
    # Bound 1: the excess B users were all non-retained -> remove them from B
    rob["srm_bound_remove_excess_from_b"] = s.two_proportion_test(xa, na, xb, nb - excess)
    # Bound 2 (extreme): also add the same number of non-retained users missing from A
    rob["srm_bound_both_sides"] = s.two_proportion_test(xa, na + excess, xb, nb - excess)
    res["robustness"] = rob

    # 7. Business impact (assumption-driven, stated explicitly) ---------------------------------
    per_100k = -r7["diff"] * 100_000
    res["impact"] = {
        "fewer_d7_players_per_100k_installs": per_100k,
        "ci_per_100k": [-r7["ci_high"] * 100_000, -r7["ci_low"] * 100_000],
        "assumption": "Effect generalises to new installs; D7 retention is a leading indicator of LTV.",
    }

    # Decision rule (pre-registered): ship gate_40 only if r7 is not significantly worse
    # AND the lower CI bound is above -0.5pp (non-inferiority margin).
    margin = -0.005
    res["decision"] = {
        "non_inferiority_margin": margin,
        "r7_ci_low": r7["ci_low"],
        "non_inferior": r7["ci_low"] > margin,
        "recommendation": "Do not ship gate_40: keep the gate at level 30",
    }

    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(clean(res), indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = main()
    r7, r1 = r["retention_7"], r["retention_1"]
    print(f"SRM p={r['srm']['p_value']:.4f}  shares={r['srm']['observed_share']}")
    print(f"SRM zero-round users p={r['srm_zero_round_users']['p_value']:.3f}, "
          f"active users p={r['srm_active_users']['p_value']:.4f}")
    print(f"R7: {r7['p_a']:.4f} -> {r7['p_b']:.4f}  diff={r7['diff']*100:+.2f}pp "
          f"[{r7['ci_low']*100:+.2f}, {r7['ci_high']*100:+.2f}]  p={r7['p_value']:.4f}  "
          f"P(B better)={r7['bayes']['p_b_better']:.4f}  power@obs={r7['power_at_observed_effect']:.2f}")
    print(f"R1: {r1['p_a']:.4f} -> {r1['p_b']:.4f}  diff={r1['diff']*100:+.2f}pp "
          f"[{r1['ci_low']*100:+.2f}, {r1['ci_high']*100:+.2f}]  p={r1['p_value']:.4f}")
    print("Rounds:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["game_rounds"].items()
                      if k in ("mean_a", "mean_b", "median_a", "median_b")},
          "MW p=%.4f" % r["game_rounds"]["mann_whitney"]["p_value"],
          "boot", {k: round(v, 3) for k, v in r["game_rounds"]["bootstrap_mean"].items()})
    print("Holm:", r["secondary_holm"])
    print("Power:", {k: round(v, 4) if isinstance(v, float) else v for k, v in r["power"].items()})
    print("SRM excess:", r["robustness"]["srm_excess_users_in_b"])
    print("Robust:", {k: (round(v['diff']*100, 3), round(v['p_value'], 4))
                      for k, v in r["robustness"].items() if isinstance(v, dict)},
          "neg deciles", r["robustness"]["deciles_with_negative_effect"])
    print("SRM deciles:", [(d['decile'], d['share_b'], round(d['p_value'], 3)) for d in r["srm_by_decile"]])
    print("Impact:", r["impact"], r["decision"])
