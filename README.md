# Cookie Cats A/B Test: Should the Gate Move to Level 40?

**Python · SciPy · statsmodels · Bayesian inference** | 90,189 players, randomised experiment

> **Verdict: don't ship.** Moving the progress gate from level 30 to level 40 cuts **7-day retention by 0.82pp** (19.02% → 18.20%, 95% CI −1.33 to −0.31pp, p = 0.0016), which is about **820 fewer day-7 players per 100K installs**, with no gain elsewhere. The test also shows a **Sample Ratio Mismatch**, which I diagnose and stress-test; the decision holds even under worst-case assumptions.
>
> 📄 **[One-page decision memo →](MEMO.md)**

![Retention by arm](reports/figures/01_retention_by_arm.png)

---

## 1. The experiment
Cookie Cats is a mobile puzzle game. At certain levels a **gate** forces players to wait or pay before continuing. Players were randomly assigned to:
- **Control:** gate at level 30 (current game)
- **Treatment:** gate at level 40

| Metric | Role | Why |
|---|---|---|
| 7-day retention | **Primary** | Best early signal of long-term value |
| 1-day retention | Secondary | Early experience |
| Game rounds in the first 14 days | Secondary | Engagement |

**Decision rule (set before analysis):** ship gate 40 only if 7-day retention is not worse by more than **0.5pp**, meaning the lower end of the 95% CI must be above −0.5pp.

## 2. Is the experiment trustworthy?

### Sample Ratio Mismatch (SRM)
![SRM by decile](reports/figures/04_srm_by_decile.png)

Gate 40 got **45,489** players and gate 30 got **44,700**, a 50.44% share against a planned 50%. The χ² test gives **p = 0.0086**.
- That fails the usual 0.05 cut-off, but passes the 0.001 threshold large experimentation platforms use to avoid false alarms.
- The surplus is spread across 9 of 10 user-ID deciles, so it's a small systematic bias, not one broken batch.
- It's larger among players with zero rounds (48.5/51.5). They never reached any gate, so this points at assignment or logging, not the game.
- **Stress test:** see the robustness section below. The decision survives worst-case assumptions.

### Power
![Power curve](reports/figures/06_power_curve.png)

With 44.7K players per arm, the test detects 7-day retention changes of **0.73pp or more** at 80% power. Power at the observed effect is **89%**, so this isn't an underpowered fluke.

### Data quality
- No duplicate players and no missing values.
- One player logged **49,854 rounds**, 17× the next-highest. It's excluded from the game-rounds analysis; including or excluding it doesn't change retention.
- 3,994 players never played a round. They're kept in the main analysis (they were randomised) and dropped in a robustness check.

## 3. Results

### Primary: 7-day retention ↓ significant
| | Value |
|---|---|
| Gate 30 → Gate 40 | 19.02% → 18.20% |
| Absolute difference | **−0.82pp**, 95% CI [−1.33, −0.31] |
| Relative change | **−4.3%**, 95% CI [−6.9%, −1.7%] |
| Two-proportion z-test | z = −3.16, **p = 0.0016** |
| Bootstrap (100K resamples) | 99.9% of resamples show a drop |
| Bayesian (Beta-Binomial, flat prior) | **P(gate 40 better) = 0.07%** |

![Bootstrap](reports/figures/02_bootstrap_r7.png)
![Posterior](reports/figures/03_posterior_r7.png)

### Secondary metrics: no significant change (Holm-adjusted)
| Metric | Gate 30 | Gate 40 | Test | Raw p | Holm p |
|---|---|---|---|---|---|
| 1-day retention | 44.82% | 44.23% | z-test | 0.074 | 0.10 |
| Game rounds | median 17, mean 51.3 | median 16, mean 51.3 | Mann-Whitney U | 0.051 | 0.10 |

Game rounds are extremely skewed (median 17, max 2,961 after the outlier), so I used a **rank-based Mann-Whitney test** plus a **bootstrap CI on the mean**, not a t-test.

### Robustness
![Robustness](reports/figures/05_robustness_forest.png)

| Scenario | Δ 7-day retention | p |
|---|---|---|
| Main result | −0.82pp | 0.0016 |
| Without the outlier | −0.82pp | 0.0016 |
| Active players only | −0.81pp | 0.0026 |
| **SRM worst case:** the 394 surplus gate-40 players were all non-retainers | −0.66pp | 0.011 |
| **SRM extreme:** also add 394 non-retainers missing from gate 30 | −0.49pp | 0.056 |

Even under the extreme scenario, gate 40 is never better and it still fails the −0.5pp margin.

## 4. Recommendation
**Keep the gate at level 30.** Gate 40 costs about **820 day-7 players per 100K installs** (95% CI 310 to 1,330) and gains nothing on engagement or day-1 retention. The likely reason: the earlier break slows how fast players burn through the content, which keeps them coming back. Next steps are in the [memo](MEMO.md).

## 5. Analytical choices worth defending
| Choice | Why |
|---|---|
| Pooled SE for the p-value, unpooled SE for the CI | The pooled SE is correct under H₀; the unpooled SE estimates the actual difference |
| Delta-method CI for relative lift | Ratios aren't normally distributed; the log transform fixes that |
| Mann-Whitney for game rounds, not a t-test | Heavy tails: one player has 49,854 rounds |
| Holm correction on secondary metrics | Two extra tests inflate the false-positive rate |
| No segmentation by game rounds | Rounds are measured *after* treatment, so splitting by them would bias the comparison. User-ID deciles are used instead because they're fixed before treatment. |
| Non-inferiority margin set in advance | Stops the decision being reverse-engineered from the result |
| Bootstrap via binomial draws | Exactly equivalent to resampling users for a 0/1 metric, and ~1,000× faster |

## 6. How the methods are validated
[`tests/test_stats.py`](tests/test_stats.py) contains 10 tests:
- the z-test matches `statsmodels`
- the Holm adjustment, SRM test and sample-size formula behave correctly
- **simulations:**
  - an **A/A test** gives a 4–6% false-positive rate at α = 0.05
  - the planned sample size gives **77–83% power** for a planned 80%
  - Wald CIs cover the true effect **94–96%** of the time

## 7. Limitations
- **Retention only, no revenue data.** The business impact is in retained players, not money.
- **The SRM's root cause can't be identified** from this data. The stress test bounds its effect.
- **One game, one test period.** The effect may differ for other games or later player cohorts.

## Reproduce
```bash
pip install -r requirements.txt
python download_data.py      # Kaggle dataset, no login needed
python make_charts.py        # runs analysis.py, writes outputs/results.json + 6 charts
python -m pytest -q          # 10 method-validation tests
```

```
├── abtest/stats.py      SRM, z-test, bootstrap, Bayesian, power, Holm: small, tested functions
├── analysis.py          the analysis plan, step by step → outputs/results.json
├── make_charts.py       charts in reports/figures/
├── MEMO.md              one-page ship / don't-ship decision
└── tests/test_stats.py  validation against statsmodels + simulation checks
```

*Data: [Mobile Games A/B Testing, Cookie Cats](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing) (Kaggle).*
