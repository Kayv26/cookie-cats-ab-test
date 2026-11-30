# Decision memo: move the Cookie Cats gate from level 30 to level 40?

**Recommendation: ❌ Do not ship. Keep the gate at level 30.**

| | Gate 30 (control) | Gate 40 (treatment) | Difference (95% CI) | Verdict |
|---|---|---|---|---|
| **7-day retention** *(primary)* | 19.02% | 18.20% | **−0.82pp** (−1.33 to −0.31) · −4.3% relative | Significantly worse, p = 0.0016 |
| 1-day retention | 44.82% | 44.23% | −0.59pp (−1.24 to +0.06) | Not significant (Holm p = 0.10) |
| Game rounds (median) | 17 | 16 | Mean diff −0.04 rounds (−1.31 to +1.35) | Not significant (Holm p = 0.10) |

### Why
- **Gate 40 loses players.** Moving the gate later lowers 7-day retention by 0.82 percentage points. The Bayesian probability that gate 40 is better is **0.07%**, and 99.9% of bootstrap resamples show a drop.
- **The cost:** about **820 fewer players still active on day 7 per 100,000 installs** (95% CI: 310 to 1,330). D7 retention is the strongest early signal of lifetime value in mobile games.
- **No offsetting gain:** engagement (game rounds) and day-1 retention don't improve either.
- **The likely mechanism:** an earlier gate forces a break, which slows down how fast players burn through the content. Pushing it later means more players finish the early levels, get bored, and leave before day 7.

### Can we trust it?
- **Power:** with 44.7K players per arm, the test can detect a change of 0.73pp or more. The observed effect is larger than that, and power at that effect size is 89%.
- **Robustness:** the result holds after removing the 49,854-round outlier, for active players only, and in 8 of 10 user-ID slices.
- **⚠ Sample Ratio Mismatch:** gate 40 received 50.44% of players instead of 50%: 789 more players, of whom ~394 are the excess over an even split (χ² p = 0.0086). That fails the standard 0.05 check, but passes the stricter 0.001 threshold large platforms use.
  - The imbalance is spread across all user-ID slices, not concentrated in one.
  - **Worst case 1:** if all 394 surplus gate-40 players were non-retainers, the drop is still significant (−0.66pp, p = 0.011).
  - **Worst case 2:** only if we also assume 394 non-retained players are missing from gate 30 does the drop become borderline (−0.49pp, p = 0.056). Even then, gate 40 is never better.
  - **The decision doesn't change.**

### Decision rule (set before looking at results)
Ship gate 40 only if 7-day retention is **not worse by more than 0.5pp**, meaning the lower end of the 95% CI must be above −0.5pp. The observed lower bound is **−1.33pp**, so gate 40 fails.

### Next steps
1. **Engineering:** find the cause of the Sample Ratio Mismatch before the next test. The zero-round players are split 48.5/51.5, which points at install or logging, not at the game itself.
2. If design still wants a later gate, re-test it with a **soft gate** (e.g. a reward for waiting) rather than moving the hard gate.

*Method details, code and validation tests: see [README](README.md).*
