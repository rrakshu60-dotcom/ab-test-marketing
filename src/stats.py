"""Frequentist + Bayesian tests for a two-arm conversion experiment, power analysis and segment heterogeneity."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


def summary(df: pd.DataFrame) -> pd.DataFrame:
    s = df.groupby("group").converted.agg(users="size", conversions="sum", rate="mean")
    return s.reindex(["control", "treatment"])


def srm_test(df: pd.DataFrame, planned: dict) -> dict:
    """Sample-ratio mismatch: chi-square goodness-of-fit of observed group sizes vs the planned allocation."""
    obs = df.group.value_counts().reindex(["control", "treatment"]).values
    p = np.array([planned["control"], planned["treatment"]], float); p = p / p.sum()
    chi2, pv = stats.chisquare(obs, p * obs.sum())
    return {"observed_control_share": obs[0] / obs.sum(), "planned_control_share": p[0], "chi2": chi2, "p_value": pv}


def covariate_balance(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Randomisation check: is each pre-assignment covariate distributed the same in both arms?"""
    rows = []
    for c in cols:
        ct = pd.crosstab(df[c], df.group)
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        rows.append({"covariate": c, "chi2": chi2, "dof": dof, "p_value": p, "cramers_v": v})
    return pd.DataFrame(rows)


def two_proportion(k_c, n_c, k_t, n_t, alpha=0.05) -> dict:
    """Pooled z-test (hypothesis test) + unpooled Wald CI for the absolute difference + delta-method CI for relative lift."""
    pc, pt = k_c / n_c, k_t / n_t
    pp = (k_c + k_t) / (n_c + n_t)
    z = (pt - pc) / np.sqrt(pp * (1 - pp) * (1 / n_c + 1 / n_t))
    p = 2 * stats.norm.sf(abs(z))
    zc = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(pc * (1 - pc) / n_c + pt * (1 - pt) / n_t)
    # relative lift CI via log-ratio delta method
    se_log = np.sqrt((1 - pt) / (pt * n_t) + (1 - pc) / (pc * n_c))
    rr = pt / pc
    return {"control_rate": pc, "treatment_rate": pt, "abs_diff": pt - pc, "abs_ci": (pt - pc - zc * se, pt - pc + zc * se),
            "rel_lift": rr - 1, "rel_ci": (rr * np.exp(-zc * se_log) - 1, rr * np.exp(zc * se_log) - 1), "z": z, "p_value": p}


def chi_square_and_fisher(k_c, n_c, k_t, n_t) -> dict:
    t = np.array([[k_c, n_c - k_c], [k_t, n_t - k_t]])
    chi2, p, _, _ = stats.chi2_contingency(t, correction=False)
    return {"chi2": chi2, "p_chi2": p, "p_fisher": stats.fisher_exact(t)[1]}


def bootstrap_diff(df: pd.DataFrame, n=2000, seed=0, alpha=0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    c = df.loc[df.group == "control", "converted"].values; t = df.loc[df.group == "treatment", "converted"].values
    # resample counts from a binomial — equivalent to resampling rows for a 0/1 outcome, but O(1) memory
    d = rng.binomial(len(t), t.mean(), n) / len(t) - rng.binomial(len(c), c.mean(), n) / len(c)
    return tuple(np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def bayesian(k_c, n_c, k_t, n_t, draws=200_000, seed=0) -> dict:
    """Beta(1,1) priors. P(treatment better), expected loss of shipping each arm, credible interval of lift."""
    rng = np.random.default_rng(seed)
    pc = rng.beta(1 + k_c, 1 + n_c - k_c, draws); pt = rng.beta(1 + k_t, 1 + n_t - k_t, draws)
    lift = pt / pc - 1
    return {"p_treatment_better": float((pt > pc).mean()),
            "expected_loss_ship_treatment": float(np.maximum(pc - pt, 0).mean()),
            "expected_loss_ship_control": float(np.maximum(pt - pc, 0).mean()),
            "lift_credible_95": tuple(np.percentile(lift, [2.5, 97.5]))}


def power_analysis(pc, pt, n_c, n_t, alpha, target_power) -> dict:
    """Achieved power for the observed effect, MDE for this design, and n needed with a 50/50 split."""
    pw = NormalIndPower()
    ratio = n_t / n_c
    es = proportion_effectsize(pt, pc)
    achieved = pw.power(effect_size=abs(es), nobs1=n_c, alpha=alpha, ratio=ratio)
    mde_es = pw.solve_power(nobs1=n_c, alpha=alpha, power=target_power, ratio=ratio)
    # convert Cohen's h back to an absolute rate difference around the control rate
    mde_rate = np.sin(np.arcsin(np.sqrt(pc)) + mde_es / 2) ** 2 - pc
    n_balanced = pw.solve_power(effect_size=abs(es), alpha=alpha, power=target_power, ratio=1.0)
    n_current = pw.solve_power(effect_size=abs(es), alpha=alpha, power=target_power, ratio=ratio)
    return {"cohens_h": es, "achieved_power": achieved, "mde_abs": mde_rate, "mde_rel": mde_rate / pc,
            "n_per_arm_balanced": int(np.ceil(n_balanced)), "total_n_balanced": int(np.ceil(n_balanced) * 2),
            "total_n_current_ratio": int(np.ceil(n_current) * (1 + ratio))}


def segment_lifts(df: pd.DataFrame, seg: str, alpha: float, min_n: int, method: str) -> pd.DataFrame:
    rows = []
    for lvl, g in df.groupby(seg, observed=True):
        s = g.groupby("group").converted.agg(["sum", "size"]).reindex(["control", "treatment"])
        if s["size"].isna().any() or s["size"].min() < min_n:
            continue
        r = two_proportion(s.loc["control", "sum"], s.loc["control", "size"], s.loc["treatment", "sum"], s.loc["treatment", "size"], alpha)
        rows.append({"segment": seg, "level": str(lvl), "control_users": int(s.loc["control", "size"]),
                     "treatment_users": int(s.loc["treatment", "size"]),
                     "min_arm_conversions": int(s["sum"].min()), "control_rate": r["control_rate"],
                     "treatment_rate": r["treatment_rate"], "abs_diff": r["abs_diff"], "ci_low": r["abs_ci"][0],
                     "ci_high": r["abs_ci"][1], "rel_lift": r["rel_lift"], "p_value": r["p_value"]})
    out = pd.DataFrame(rows)
    if len(out):
        rej, padj, _, _ = multipletests(out.p_value, alpha=alpha, method=method)
        out["p_adjusted"] = padj; out["significant_after_fdr"] = rej
    return out


def heterogeneity(df: pd.DataFrame, seg: str, min_n: int = 0, min_conv: int = 5) -> dict:
    """Likelihood-ratio test: does the treatment effect differ across segment levels? (logit with interaction).
    Levels where either arm has < min_n users or < min_conv conversions are excluded (avoids separation)."""
    d = df[["converted", "group", seg]].dropna().copy()
    cell = d.groupby([seg, "group"], observed=True).converted.agg(["size", "sum"]).unstack("group")
    ok = cell[(cell["size"].min(axis=1) >= min_n) & (cell["sum"].min(axis=1) >= min_conv)].index
    d = d[d[seg].isin(ok)]
    d["treat"] = (d.group == "treatment").astype(int); d["seg"] = d[seg].astype(str)
    if d.seg.nunique() < 2:
        return {"segment": seg, "lr_stat": np.nan, "dof": 0, "p_value": np.nan, "levels_used": int(d.seg.nunique()), "converged": False}
    m0 = smf.logit("converted ~ treat + C(seg)", d).fit(disp=0, maxiter=200)
    m1 = smf.logit("converted ~ treat * C(seg)", d).fit(disp=0, maxiter=200)
    lr = 2 * (m1.llf - m0.llf); dof = m1.df_model - m0.df_model
    return {"segment": seg, "lr_stat": lr, "dof": int(dof), "p_value": stats.chi2.sf(lr, dof),
            "levels_used": int(d.seg.nunique()), "converged": bool(m0.mle_retvals["converged"] and m1.mle_retvals["converged"])}


def exposure_curve(df: pd.DataFrame, bins: int) -> pd.DataFrame:
    d = df.dropna(subset=["exposure"]).copy()
    d["exposure_bin"] = pd.qcut(d.exposure, bins, duplicates="drop")
    g = d.groupby(["exposure_bin", "group"], observed=True).converted.agg(["mean", "size"]).unstack("group")
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g["median_exposure"] = d.groupby("exposure_bin", observed=True).exposure.median()
    return g.reset_index().assign(exposure_bin=lambda x: x.exposure_bin.astype(str))
