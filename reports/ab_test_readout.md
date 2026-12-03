# A/B test readout (auto-generated)

_Source: Kaggle `faviovaz/marketing-ab-testing` · control = **psa**, treatment = **ad** · α = 0.05, SRM α = 0.001._

## Decision: **SHIP treatment**

treatment converts better (p=1.7e-13), CI excludes 0, P(better)=1.000.

## 1. Results

| arm | users | conversions | conversion rate |
|---|---:|---:|---:|
| control (psa) | 23,524 | 420 | 1.785% |
| treatment (ad) | 564,577 | 14,423 | 2.555% |

- Absolute difference: **+0.769 pp** (95% CI +0.595 to +0.943 pp; bootstrap +0.598 to +0.943 pp).
- Relative lift: **+43.1%** (95% CI +30.0% to +57.5%).
- Two-proportion z = 7.37, p < 1e-12; χ² = 54.3, Fisher exact p < 1e-12 — all tests agree.
- Bayesian (Beta(1,1) priors): P(treatment > control) = **1.0000**; 95% credible lift +29.9% to +57.5%; expected loss if we ship treatment = 0.0000 pp.

- Impact: the treatment produced about **4,343 incremental conversions** among 564,577 treated users (range 3,360–5,326).

## 2. Is the experiment trustworthy?

- **Sample-ratio mismatch:** observed control share 4.00% vs planned 4.00% — χ² = 0.00, p = 1 → no SRM detected.
  - _Assumption:_ Dataset description: the majority are shown ads, a small portion a PSA. Exact plan not published — 4/96 assumed; change here if known.
- Covariate balance (post-assignment attributes — a sanity check, not a randomisation proof; with n this large p-values are always tiny, so the effect size Cramér's V is judged against 0.05):
  - most_ads_day: χ² = 235.6 (dof 6), p < 1e-12, V = 0.0200 → negligible difference between arms.
  - most_ads_hour: χ² = 93.0 (dof 3), p < 1e-12, V = 0.0126 → negligible difference between arms.
- Integrity summary: 588,101 rows read → 588,101 analysed.

## 3. Power and design

- Minimum detectable effect at 80% power with this allocation and sample: **0.255 pp** (14.3% relative) — the observed effect is 3.0× the MDE.
- (Post-hoc power at the observed effect, h = 0.0530: 100.0% — shown for completeness; the MDE is the meaningful design metric.)
- Users needed for 80% power on the observed effect: 11,176 with a 50/50 split vs 72,775 with the current split — the unbalanced design needs 6.5× more traffic for the same power.

## 4. Segments (multiple-testing controlled)

Benjamini–Hochberg FDR across 11 segment cells. **Caveat:** 'most ads day/hour' are derived from the impressions each user received, i.e. measured after assignment; segment lifts are exploratory and need a follow-up test before targeting.

- **most_ads_day**: lift largest for Tuesday (+1.60 pp) and smallest for Thursday (+0.14 pp); 5/7 cells significant after FDR. Interaction LR test p = 0.013 → the effect appears to differ across levels — a hypothesis for a targeted follow-up test.
- **most_ads_hour**: lift largest for 00-05 (+1.21 pp) and smallest for 18-23 (+0.68 pp); 4/4 cells significant after FDR. Interaction LR test p = 0.23 → no evidence the effect differs across levels.
- ⚠ Cells with < 5 conversions in an arm (unstable estimates, excluded from the interaction test): most_ads_hour 00-05.

| segment       | level     |   control_users |   treatment_users |   min_arm_conversions | control_rate   | treatment_rate   | abs_diff   |   p_adjusted | significant_after_fdr   |
|:--------------|:----------|----------------:|------------------:|----------------------:|:---------------|:-----------------|:-----------|-------------:|:------------------------|
| most_ads_day  | Monday    |            3502 |             83571 |                    79 | 2.256%         | 3.324%           | +1.068 pp  |      0.0012  | True                    |
| most_ads_day  | Tuesday   |            2907 |             74572 |                    42 | 1.445%         | 3.044%           | +1.599 pp  |      4.6e-06 | True                    |
| most_ads_day  | Wednesday |            3490 |             77418 |                    55 | 1.576%         | 2.536%           | +0.960 pp  |      0.0012  | True                    |
| most_ads_day  | Thursday  |            3905 |             79077 |                    79 | 2.023%         | 2.164%           | +0.141 pp  |      0.55    | False                   |
| most_ads_day  | Friday    |            3803 |             88805 |                    62 | 1.630%         | 2.246%           | +0.616 pp  |      0.016   | True                    |
| most_ads_day  | Saturday  |            2858 |             78802 |                    40 | 1.400%         | 2.131%           | +0.731 pp  |      0.013   | True                    |
| most_ads_day  | Sunday    |            3059 |             82332 |                    63 | 2.059%         | 2.462%           | +0.402 pp  |      0.18    | False                   |
| most_ads_hour | 00-05     |             735 |             19102 |                     1 | 0.136%         | 1.345%           | +1.209 pp  |      0.0045  | True                    |
| most_ads_hour | 06-11     |            5727 |            136526 |                    72 | 1.257%         | 2.116%           | +0.859 pp  |      1.6e-05 | True                    |
| most_ads_hour | 12-17     |           10914 |            246925 |                   220 | 2.016%         | 2.767%           | +0.751 pp  |      1e-05   | True                    |
| most_ads_hour | 18-23     |            6148 |            162024 |                   127 | 2.066%         | 2.743%           | +0.678 pp  |      0.0018  | True                    |

## 5. Exposure (descriptive only)

- Exposure is measured after assignment — descriptive only, not causal. Users who saw more impressions convert more in **both** arms (control 0.14% → 8.41%; treatment 0.19% → 14.60% from the lowest to highest exposure decile), so exposure mostly reflects engagement.
- The treatment–control gap in the top decile is +6.19 pp vs +0.05 pp in the bottom decile.

## Method notes

- Pooled-variance z-test for the hypothesis; unpooled Wald interval for the difference; log-ratio delta method for relative lift.
- SRM tested before reading results. Balance is judged by effect size (Cramér's V), because with ~10⁵ users every p-value is tiny.
- Segment p-values corrected with Benjamini–Hochberg; heterogeneity tested with a logistic-regression interaction (likelihood ratio).
- Exposure is a post-assignment variable, so its curves are not causal estimates.
