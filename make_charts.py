"""Charts for the README and memo.  python make_charts.py  (runs the analysis first)"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

import analysis
from abtest import stats as s

FIG = Path(__file__).parent / "reports" / "figures"
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CTRL, TREAT, BAD, GOOD = "#2a78d6", "#eb6834", "#d03b3b", "#1baf7a"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK_2, "axes.edgecolor": AXIS, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 30, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False,
})


def sub(ax, t):
    ax.text(0, 1.025, t, transform=ax.transAxes, color=INK_2, fontsize=9.5, va="bottom")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160)
    plt.close(fig)


def retention_ci(r):
    """1. Retention rate per arm with 95% CIs, both metrics."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, label in zip(axes, ["retention_1", "retention_7"], ["1-day retention", "7-day retention"]):
        t = r[key]
        for i, (p, n, c, name) in enumerate([(t["p_a"], t["n_a"], CTRL, "Gate 30\n(control)"),
                                              (t["p_b"], t["n_b"], TREAT, "Gate 40\n(treatment)")]):
            se = np.sqrt(p * (1 - p) / n)
            ax.errorbar(i, p * 100, yerr=1.96 * se * 100, fmt="o", color=c, ms=10, mec=SURFACE, mew=2,
                        elinewidth=2.5, capsize=0)
            ax.text(i + 0.12, p * 100, f"{p:.2%}", va="center", color=INK, fontweight="bold")
        ax.set_xticks([0, 1], ["Gate 30\n(control)", "Gate 40\n(treatment)"])
        ax.set_xlim(-0.5, 1.7)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
        ax.yaxis.grid(True)
        sig = "significant" if t["p_value"] < 0.05 else "not significant"
        ax.set_title(label)
        sub(ax, f"Δ {t['diff']*100:+.2f}pp  ·  p = {t['p_value']:.4f} ({sig})")
    fig.suptitle("Moving the gate to level 40 lowers retention", x=0.01, ha="left", fontsize=14,
                 fontweight="bold")
    save(fig, "01_retention_by_arm.png")


def bootstrap(r):
    """2. Bootstrap distribution of the 7-day retention difference."""
    d = r["retention_7"]["bootstrap"]["draws"] * 100
    lo, hi = np.quantile(d, [0.025, 0.975])
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(d, bins=80, color=TREAT, alpha=0.85, edgecolor=SURFACE, linewidth=0.3)
    ax.axvline(0, color=INK, lw=1.2, ls="--")
    ax.text(0.03, ax.get_ylim()[1] * 0.92, "no effect", color=INK_2, fontsize=9)
    ax.axvspan(lo, hi, color=TREAT, alpha=0.08)
    ax.text((lo + hi) / 2, ax.get_ylim()[1] * 0.02, f"95% CI [{lo:.2f}, {hi:.2f}]pp", color=INK_2, fontsize=9, ha="center")
    ax.set_xlabel("Gate 40 − Gate 30, 7-day retention (percentage points)")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title("99.9% of 100,000 bootstrap resamples show a drop")
    sub(ax, f"Share of resamples where Gate 40 is worse: {r['retention_7']['bootstrap']['p_b_worse']:.2%}")
    save(fig, "02_bootstrap_r7.png")


def posterior(r):
    """3. Bayesian posteriors of 7-day retention."""
    b = r["retention_7"]["bayes"]
    fig, ax = plt.subplots(figsize=(9, 4))
    for arr, c, name in [(b["post_a"], CTRL, "Gate 30"), (b["post_b"], TREAT, "Gate 40")]:
        ax.hist(arr * 100, bins=120, color=c, alpha=0.75, label=name, density=True, edgecolor="none")
    ax.legend(loc="upper left")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax.set_xlabel("7-day retention rate (posterior)")
    ax.set_title(f"P(Gate 40 is better) = {b['p_b_better']:.2%}")
    sub(ax, "Beta-Binomial model, flat prior: the two posteriors barely overlap")
    save(fig, "03_posterior_r7.png")


def srm(r):
    """4. SRM: share of users in Gate 40, overall and by user-id decile."""
    dec = r["srm_by_decile"]
    x = [d["decile"] for d in dec]
    y = [d["share_b"] * 100 for d in dec]
    n = np.mean([d["n"] for d in dec])
    band = 1.96 * np.sqrt(0.25 / n) * 100
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axhspan(50 - band, 50 + band, color=GRID, alpha=0.7, label="95% range if split were 50/50")
    ax.axhline(50, color=MUTED, lw=1)
    ax.plot(x, y, "o-", color=TREAT, lw=2, ms=7, mec=SURFACE, mew=1.5, label="Observed share in Gate 40")
    ax.axhline(r["srm"]["observed_share"][1] * 100, color=TREAT, ls="--", lw=1)
    ax.text(10.3, r["srm"]["observed_share"][1] * 100 + 0.08, f"overall {r['srm']['observed_share'][1]:.2%}",
            color=TREAT, va="bottom", fontsize=9)
    ax.set_xticks(x, [f"D{i}" for i in x])
    ax.set_xlabel("User-ID decile")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax.set_xlim(0.5, 11.5)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title("Sample Ratio Mismatch: Gate 40 is slightly over-filled everywhere")
    sub(ax, f"χ² p = {r['srm']['p_value']:.4f}: fails at 0.05, passes the strict 0.001 threshold  ·  "
            f"9 of 10 deciles above 50%")
    save(fig, "04_srm_by_decile.png")


def robustness(r):
    """5. Forest plot: the effect under every robustness scenario."""
    rob = r["robustness"]
    rows = [("Main result (all users)", r["retention_7"]),
            ("Excluding 49,854-round outlier", rob["r7_excluding_outlier"]),
            ("Active users only (≥1 round)", rob["r7_active_users_only"]),
            ("SRM worst case: drop 394 non-retained from Gate 40", rob["srm_bound_remove_excess_from_b"]),
            ("SRM extreme: both sides adjusted", rob["srm_bound_both_sides"])]
    rows += [(f"User-ID decile {d['decile']}", d) for d in rob["r7_by_decile"]]
    fig, ax = plt.subplots(figsize=(9, 6.2))
    for i, (name, t) in enumerate(rows):
        y = len(rows) - 1 - i
        c = TREAT if i < 5 else MUTED
        ax.plot([t["ci_low"] * 100, t["ci_high"] * 100], [y, y], color=c, lw=2.2 if i < 5 else 1.5)
        ax.plot(t["diff"] * 100, y, "o", color=c, ms=8 if i < 5 else 5, mec=SURFACE, mew=1.5)
    ax.axvline(0, color=INK, lw=1, ls="--")
    ax.axvline(-0.5, color=BAD, lw=1, ls=":")
    ax.text(-0.53, len(rows) - 0.55, "−0.5pp margin", color=BAD, fontsize=8, ha="right", va="center")
    ax.set_yticks(range(len(rows)), [n for n, _ in rows][::-1], fontsize=8.5)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.axhline(len(rows) - 5.5, color=GRID, lw=1)
    ax.set_xlabel("Δ 7-day retention, Gate 40 − Gate 30 (pp, 95% CI)")
    ax.xaxis.grid(True)
    ax.set_title("The drop holds in every robustness check")
    sub(ax, "Only the most extreme SRM scenario touches zero  ·  grey = user-ID deciles (8 of 10 negative)")
    save(fig, "05_robustness_forest.png")


def power_curve(r):
    """6. Minimum detectable effect vs sample size."""
    p = r["retention_7"]["p_a"]
    ns = np.linspace(5_000, 150_000, 300)
    mde = [s.mde_for_sample(p, int(n)) * 100 for n in ns]
    n_act = min(r["retention_7"]["n_a"], r["retention_7"]["n_b"])
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(ns / 1000, mde, color=CTRL, lw=2)
    ax.plot(n_act / 1000, r["power"]["mde_abs_retention_7"] * 100, "o", color=CTRL, ms=9, mec=SURFACE, mew=2)
    ax.annotate(f"This test: {n_act/1000:.1f}K per arm\ndetects ≥ {r['power']['mde_abs_retention_7']*100:.2f}pp",
                (n_act / 1000, r["power"]["mde_abs_retention_7"] * 100), xytext=(20, 25),
                textcoords="offset points", color=INK_2, fontsize=9)
    ax.axhline(abs(r["retention_7"]["diff"]) * 100, color=TREAT, ls="--", lw=1)
    ax.text(150, abs(r["retention_7"]["diff"]) * 100 + 0.03, f"observed effect {abs(r['retention_7']['diff'])*100:.2f}pp",
            color=TREAT, ha="right", fontsize=9)
    ax.set_xlabel("Users per arm (thousands)")
    ax.set_ylabel("Minimum detectable effect (pp)")
    ax.yaxis.grid(True)
    ax.set_ylim(0)
    ax.set_title("The test was big enough to detect this effect")
    sub(ax, f"80% power, α = 0.05, baseline 7-day retention {p:.1%}  ·  power at the observed effect: "
            f"{r['retention_7']['power_at_observed_effect']:.0%}")
    save(fig, "06_power_curve.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    r = analysis.main()
    for f in (retention_ci, bootstrap, posterior, srm, robustness, power_curve):
        f(r)
    print("drew 6 charts")


if __name__ == "__main__":
    main()
