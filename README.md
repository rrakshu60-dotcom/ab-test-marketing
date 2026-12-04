# Marketing A/B Test

A full readout of an ads-versus-PSA experiment on 588,101 users: trust checks, the main test, a Bayesian view, power, segments and a decision.

![Conversion rate by arm with 95% intervals](reports/figures/01_conversion_ci.png)

## Business question

Did showing ads (treatment) instead of a public-service announcement (control) increase conversion, and should the ads be shipped?

## Data

[Marketing A/B Testing](https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing) on Kaggle: 588,101 users, each with their group, whether they converted, how many ads they saw, and the day and hour they saw the most ads. Released as CC0.

## Key findings

All numbers come from [`reports/ab_test_readout.md`](reports/ab_test_readout.md), which `run_analysis.py` writes from the data.

| | Control (PSA) | Treatment (ad) |
|---|---:|---:|
| Users | 23,524 | 564,577 |
| Conversion rate | 1.785% | 2.555% |

1. **Decision: ship the ads.** Conversion rose by 0.769 percentage points (95% CI +0.595 to +0.943), a relative lift of 43.1% (95% CI +30.0% to +57.5%).
2. The z-test (z = 7.37), chi-square and Fisher's exact test all give p < 1e-12. A bootstrap interval agrees with the analytic one.
3. The Bayesian probability that the ads are better is 1.0000, and the expected loss from shipping them is 0.0000 pp.
4. The ads produced about 4,343 extra conversions among treated users (range 3,360 to 5,326).
5. The experiment can be trusted. There is no sample-ratio mismatch against the assumed 96/4 split, and the arms are balanced on the recorded attributes (Cramér's V at most 0.02).
6. The minimum detectable effect was 0.255 pp, and the observed effect is 3.0 times that. A 50/50 split would have needed 11,176 users for 80% power instead of 72,775, which is 6.5 times less traffic.
7. The lift varies by the day users saw the most ads: +1.60 pp on Tuesday, +0.14 pp on Thursday (not significant after correction). The interaction test gives p = 0.013. These attributes are recorded after assignment, so the segment results are ideas for a follow-up test, not targeting rules.

![Segment lifts after FDR correction](reports/figures/02_segment_forest.png)

## How it was built

All the statistics are in `src/stats.py`; `src/analysis.py` writes the readout.

| Step | Method |
|---|---|
| Data integrity | duplicate users, users in both arms (removed), unknown labels and unreadable outcomes, all logged |
| Sample-ratio mismatch | chi-square goodness of fit against the planned split, at α = 0.001 |
| Balance | chi-square and Cramér's V per attribute, judged on effect size because n is large |
| Main test | pooled two-proportion z-test, Wald interval for the difference, delta-method interval for the relative lift, chi-square and Fisher checks, bootstrap interval |
| Bayesian | Beta-Binomial posteriors, probability of being better, expected loss, credible interval |
| Power | minimum detectable effect for the actual split; users needed at 50/50 against the actual split |
| Segments | lift and interval per cell, Benjamini-Hochberg correction, logistic-regression interaction test that skips sparse cells |
| Exposure | conversion by impression decile, marked as descriptive only |
| Decision rule | sample-ratio mismatch gives INVALID; a significant positive effect gives SHIP; a significant negative one gives DO NOT SHIP; otherwise INCONCLUSIVE |

Column names, group labels, the planned split, α, power and segment bins are in `config/settings.json`, so any two-arm conversion test can be run. The tests check the z-test and power functions against statsmodels. They also check that renamed columns and 1/0 outcomes give the same answer, and that a broken split is flagged as INVALID.

## How to run

```bash
pip install -r requirements.txt
python run_analysis.py --download            # download from Kaggle and write the readout
python run_analysis.py --input my_test.csv   # another two-arm test, after editing config/settings.json
python -m pytest                             # 12 tests on the committed 8% sample
python notebooks/build_notebook.py           # re-run the notebook
```

Kaggle credentials go in `~/.kaggle/kaggle.json` or the `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables.

## Repository layout

```
config/      settings.json
src/         config, prepare (load and check), stats (tests and intervals), analysis (readout), figures
notebooks/   walkthrough notebook
reports/     ab_test_readout.md, figures
data/        raw download and the test sample
tests/       pytest tests
```

## Skills

A/B testing, hypothesis testing, confidence intervals, power analysis, Bayesian inference, multiple-testing correction, logistic regression, Python (pandas, SciPy, statsmodels).

## Licence

Code: MIT. Data: CC0 (Kaggle).
