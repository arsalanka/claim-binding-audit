# Analysis-hygiene checks (from the paper's safeguards)

The paper's engine enforced twelve checks when an agent wrote its findings. Besides the binding check (D1), the
ones below are general enough for any analyst. The thresholds (|d| >= 0.8, top three, 3.5 sigma) are the
engine's settings, not validated constants; adjust them to the domain and say so. The paper names these checks
by what they aim at, not by what they achieve: none makes an analysis correct, and some have measured costs
(last column).

| Check | Paper | Apply as | What the paper measured |
|---|---|---|---|
| Effect sweep | D2 | Rank features by \|Cohen's d\| between the focal group and the rest. Any feature with \|d\| ≥ 0.8 among the top three must be tested or discussed, not silently skipped. | Only check that raised recall of the known drivers (secondary result, not confirmed). |
| Leakage | D3 | Never name the target, a sibling label (another one-hot class of the same outcome), or a class from another dataset as a "driver". | Added runs with no claim and failed runs (not in the paper's sensitivity check). |
| Abstention | D4 | If no feature reaches \|d\| ≥ 0.8, do not state a confident single root cause; report weak or multiple contributors. | Largest effect on runs with no supported claim; on its own it also lowered the defective runs, so a lower defect count is not proof of better binding. |
| Action linked to a driver | D5 | Each recommended action targets a feature the analysis supports as a driver, is more than "monitor it", and states the expected change in the metric. | Never tested on its own. |
| Multiple comparisons | D6 | With more than three tests in a family, apply Benjamini–Hochberg (α = 0.05); a claim whose test does not survive is not supported. | No detected gain; exploratory sign of lower discovery. |
| No placeholders | base | No unfilled template text ("<value>", "TBD") in the report. | - |
| Recompute reported rates | base | Defect rates or proportions stated in the report are recomputed from the data (or the cited subset). | - |
| Grounded limits | base | Control or specification limits are grounded in a logged computation on the data and lie within mean ± 3.5σ. | - |
| Consistent targets | base | The quality characteristic monitored at the end is the one defined at the start. | - |
| No silent edits | base | Earlier results are not changed after later steps have used them. | - |

## A deterministic baseline to compare against
1. For the focal outcome, compute |Cohen's d| for every numeric feature (focal vs rest).
2. Welch t-test the top five features.
3. Benjamini–Hochberg correct across the five.
4. Report the survivors as candidates: features associated with the outcome, not yet causes.

In the paper this pipeline was a descriptive reference (not tested) and recovered every keyed driver on its three
benchmark datasets; every LLM configuration fell between it and a template that found none. Using it as a
cross-check is a suggestion, not a finding of the paper. If an analysis misses a driver this baseline finds,
the analysis needs to explain why. Binding integrity (claims match their computations) and discovery (finding
the true drivers) are different properties: check both.

## Standard definitions (use these when recomputing)
- Cohen's d (two groups): (mean_a − mean_b) / s_pooled, with s_pooled = sqrt(((n_a−1)s_a² + (n_b−1)s_b²) /
  (n_a + n_b − 2)). `ledger.py` records this d with every t-test.
- Welch t-test for unequal variances; report t, p and the two group means and sizes.
- Chi-square needs every expected count ≥ 5; otherwise Fisher's exact test (2x2) or merged levels.
- Benjamini–Hochberg: sort the family's p ascending, q_i = min over j ≥ i of p_j · m / j.
Agreement within rounding (0.02 for r, 0.05 for d, the same decade for p) is agreement, not a defect.
