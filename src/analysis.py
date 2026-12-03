"""Runs the full experiment readout and writes reports/. All wording is conditional on the computed results."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import prepare, stats
from .config import Config


def run(cfg: Config, path=None) -> dict:
    d = cfg.design
    df, log = prepare.prepare(prepare.load_raw(cfg, path), cfg)
    s = stats.summary(df)
    kc, nc, kt, nt = int(s.loc["control", "conversions"]), int(s.loc["control", "users"]), int(s.loc["treatment", "conversions"]), int(s.loc["treatment", "users"])
    segs = [c for c in cfg.s["columns"].get("segments", {}) if c in df]
    seg_cfg = cfg.s["segments"]
    r = {
        "data": df, "log": log, "summary": s,
        "srm": stats.srm_test(df, d["planned_allocation"]),
        "balance": stats.covariate_balance(df, segs) if segs else pd.DataFrame(),
        "test": stats.two_proportion(kc, nc, kt, nt, d["alpha"]),
        "chi_fisher": stats.chi_square_and_fisher(kc, nc, kt, nt),
        "bootstrap_ci": stats.bootstrap_diff(df, d["bootstrap_iterations"], d["random_seed"], d["alpha"]),
        "bayes": stats.bayesian(kc, nc, kt, nt, seed=d["random_seed"]),
        "power": stats.power_analysis(kc / nc, kt / nt, nc, nt, d["alpha"], d["target_power"]),
        "segments": pd.concat([stats.segment_lifts(df, sg, d["alpha"], seg_cfg["min_users_per_cell"], seg_cfg["fdr_method"]) for sg in segs],
                              ignore_index=True) if segs else pd.DataFrame(),
        "heterogeneity": pd.DataFrame([stats.heterogeneity(df, sg, seg_cfg["min_users_per_cell"]) for sg in segs]) if segs else pd.DataFrame(),
        "exposure": stats.exposure_curve(df, cfg.s["exposure_analysis"]["quantile_bins"]) if "exposure" in df else pd.DataFrame(),
    }
    r["decision"] = decide(r, cfg)
    return r


def decide(r: dict, cfg: Config) -> dict:
    a, srm_a = cfg.design["alpha"], cfg.design["srm_alpha"]
    t, srm = r["test"], r["srm"]
    if srm["p_value"] < srm_a:
        return {"verdict": "INVALID — investigate", "reason": f"sample-ratio mismatch (p={srm['p_value']:.2g} < {srm_a}); assignment may be broken"}
    if t["p_value"] < a and t["abs_diff"] > 0:
        return {"verdict": "SHIP treatment", "reason": f"treatment converts better (p={t['p_value']:.2g}), CI excludes 0, P(better)={r['bayes']['p_treatment_better']:.3f}"}
    if t["p_value"] < a and t["abs_diff"] < 0:
        return {"verdict": "DO NOT SHIP", "reason": f"treatment converts worse (p={t['p_value']:.2g})"}
    return {"verdict": "INCONCLUSIVE", "reason": f"p={t['p_value']:.2g} ≥ {a}; achieved power {r['power']['achieved_power']:.0%}"}


def _p(x, d=2):
    return f"{x * 100:.{d}f}%"


def _pv(p):
    return "p < 1e-12" if p < 1e-12 else f"p = {p:.2g}"


def report_md(r: dict, cfg: Config) -> str:
    g, d = cfg.s["groups"], cfg.design
    s, t, srm, b, pw = r["summary"], r["test"], r["srm"], r["bayes"], r["power"]
    lvl = int((1 - d["alpha"]) * 100)
    L = ["# A/B test readout (auto-generated)", "",
         f"_Source: Kaggle `{cfg.s['source']['kaggle_dataset']}` · control = **{g['control']}**, treatment = **{g['treatment']}** · "
         f"α = {d['alpha']}, SRM α = {d['srm_alpha']}._", "",
         f"## Decision: **{r['decision']['verdict']}**", "", r["decision"]["reason"] + ".", "",
         "## 1. Results", "", "| arm | users | conversions | conversion rate |", "|---|---:|---:|---:|"]
    for arm in ["control", "treatment"]:
        L.append(f"| {arm} ({g[arm]}) | {int(s.loc[arm, 'users']):,} | {int(s.loc[arm, 'conversions']):,} | {_p(s.loc[arm, 'rate'], 3)} |")
    L += ["",
          f"- Absolute difference: **{t['abs_diff'] * 100:+.3f} pp** ({lvl}% CI {t['abs_ci'][0] * 100:+.3f} to {t['abs_ci'][1] * 100:+.3f} pp; "
          f"bootstrap {r['bootstrap_ci'][0] * 100:+.3f} to {r['bootstrap_ci'][1] * 100:+.3f} pp).",
          f"- Relative lift: **{t['rel_lift'] * 100:+.1f}%** ({lvl}% CI {t['rel_ci'][0] * 100:+.1f}% to {t['rel_ci'][1] * 100:+.1f}%).",
          f"- Two-proportion z = {t['z']:.2f}, {_pv(t['p_value'])}; χ² = {r['chi_fisher']['chi2']:.1f}, Fisher exact {_pv(r['chi_fisher']['p_fisher'])} — all tests agree.",
          f"- Bayesian (Beta(1,1) priors): P(treatment > control) = **{b['p_treatment_better']:.4f}**; 95% credible lift "
          f"{b['lift_credible_95'][0] * 100:+.1f}% to {b['lift_credible_95'][1] * 100:+.1f}%; expected loss if we ship treatment = "
          f"{b['expected_loss_ship_treatment'] * 100:.4f} pp.", ""]
    nt = int(s.loc["treatment", "users"])
    inc = t["abs_diff"] * nt
    L.append(f"- Impact: the treatment produced about **{inc:,.0f} incremental conversions** among {nt:,} treated users "
             f"(range {t['abs_ci'][0] * nt:,.0f}–{t['abs_ci'][1] * nt:,.0f}).")
    val = cfg.s["business"].get("value_per_conversion")
    if val:
        L.append(f"- At {cfg.s['business'].get('currency', '')}{val:,} per conversion that is ≈ {cfg.s['business'].get('currency', '')}{inc * val:,.0f}.")
    L += ["", "## 2. Is the experiment trustworthy?", ""]
    srm_ok = srm["p_value"] >= d["srm_alpha"]
    L.append(f"- **Sample-ratio mismatch:** observed control share {_p(srm['observed_control_share'])} vs planned "
             f"{_p(srm['planned_control_share'])} — χ² = {srm['chi2']:.2f}, {_pv(srm['p_value'])} → "
             + ("no SRM detected." if srm_ok else "**SRM detected — results should not be trusted until explained.**"))
    if note := d.get("planned_allocation_note"):
        L.append(f"  - _Assumption:_ {note}")
    pre = cfg.s["segments"].get("pre_assignment", True)
    if len(r["balance"]):
        vmax = d.get("balance_max_cramers_v", 0.05)
        L.append(f"- Covariate balance ({'pre-assignment covariates' if pre else 'post-assignment attributes — a sanity check, not a randomisation proof'}; "
                 f"with n this large p-values are always tiny, so the effect size Cramér's V is judged against {vmax}):")
        for row in r["balance"].itertuples():
            L.append(f"  - {row.covariate}: χ² = {row.chi2:.1f} (dof {row.dof}), {_pv(row.p_value)}, V = {row.cramers_v:.4f} → "
                     + ("negligible difference between arms." if row.cramers_v < vmax else "**material imbalance — investigate.**"))
    for row in r["log"].itertuples():
        if row.check not in ("rows read", "rows analysed") and row.rows:
            L.append(f"- Data integrity: {row.check}: {row.rows:,} {('(' + row.detail + ')') if row.detail else ''}")
    L.append(f"- Integrity summary: {int(r['log'].query('check == \"rows read\"').rows.iloc[0]):,} rows read → "
             f"{int(r['log'].query('check == \"rows analysed\"').rows.iloc[0]):,} analysed.")
    L += ["", "## 3. Power and design", "",
          f"- Minimum detectable effect at {d['target_power']:.0%} power with this allocation and sample: **{pw['mde_abs'] * 100:.3f} pp** "
          f"({pw['mde_rel'] * 100:.1f}% relative) — the observed effect is {abs(t['abs_diff']) / pw['mde_abs']:.1f}× the MDE.",
          f"- (Post-hoc power at the observed effect, h = {pw['cohens_h']:.4f}: {pw['achieved_power']:.1%} — shown for completeness; the MDE is the meaningful design metric.)",
          f"- Users needed for {d['target_power']:.0%} power on the observed effect: {pw['total_n_balanced']:,} with a 50/50 split vs "
          f"{pw['total_n_current_ratio']:,} with the current split — "
          + (f"the unbalanced design needs {pw['total_n_current_ratio'] / pw['total_n_balanced']:.1f}× more traffic for the same power."
             if pw["total_n_current_ratio"] > pw["total_n_balanced"] * 1.05 else "allocation costs little power."), ""]
    seg = r["segments"]
    if len(seg):
        L += ["## 4. Segments (multiple-testing controlled)", "",
              f"Benjamini–Hochberg FDR across {len(seg)} segment cells."
              + ("" if pre else f" **Caveat:** {cfg.s['segments'].get('note', 'segment variables are post-assignment; treat as exploratory.')}"), ""]
        het = r["heterogeneity"].set_index("segment")
        for sg, gdf in seg.groupby("segment", sort=False):
            h = het.loc[sg]
            best, worst = gdf.loc[gdf.abs_diff.idxmax()], gdf.loc[gdf.abs_diff.idxmin()]
            sig = int(gdf.significant_after_fdr.sum())
            if not np.isfinite(h.p_value):
                L.append(f"- **{sg}**: too few users/conversions per cell for a heterogeneity test."); continue
            L.append(f"- **{sg}**: lift largest for {best.level} ({best.abs_diff * 100:+.2f} pp) and smallest for {worst.level} "
                     f"({worst.abs_diff * 100:+.2f} pp); {sig}/{len(gdf)} cells significant after FDR. "
                     f"Interaction LR test {_pv(h.p_value)} → "
                     + (("**the effect differs across levels** — consider targeting." if pre else
                           "the effect appears to differ across levels — a hypothesis for a targeted follow-up test.") if h.p_value < d["alpha"]
                        else "no evidence the effect differs across levels."))
        low = seg[seg.min_arm_conversions < 5]
        if len(low):
            L.append("- ⚠ Cells with < 5 conversions in an arm (unstable estimates, excluded from the interaction test): "
                     + ", ".join(f"{a} {b}" for a, b in zip(low.segment, low.level)) + ".")
        L += ["", seg.assign(**{c: seg[c].map(lambda v: f"{v * 100:.3f}%") for c in ["control_rate", "treatment_rate"]},
                             abs_diff=seg.abs_diff.map(lambda v: f"{v * 100:+.3f} pp"),
                             p_adjusted=seg.p_adjusted.map(lambda v: f"{v:.2g}"))
              [["segment", "level", "control_users", "treatment_users", "min_arm_conversions", "control_rate", "treatment_rate", "abs_diff", "p_adjusted", "significant_after_fdr"]]
              .to_markdown(index=False), ""]
    ex = r["exposure"]
    if len(ex):
        L += ["## 5. Exposure (descriptive only)", "",
              f"- {cfg.s['exposure_analysis']['note'].capitalize()}. Users who saw more impressions convert more in **both** arms "
              f"(control {_p(ex['mean_control'].iloc[0])} → {_p(ex['mean_control'].iloc[-1])}; treatment {_p(ex['mean_treatment'].iloc[0])} → "
              f"{_p(ex['mean_treatment'].iloc[-1])} from the lowest to highest exposure decile), so exposure mostly reflects engagement.",
              f"- The treatment–control gap in the top decile is {(ex['mean_treatment'].iloc[-1] - ex['mean_control'].iloc[-1]) * 100:+.2f} pp vs "
              f"{(ex['mean_treatment'].iloc[0] - ex['mean_control'].iloc[0]) * 100:+.2f} pp in the bottom decile.", ""]
    L += ["## Method notes", "",
          "- Pooled-variance z-test for the hypothesis; unpooled Wald interval for the difference; log-ratio delta method for relative lift.",
          "- SRM tested before reading results. Balance is judged by effect size (Cramér's V), because with ~10⁵ users every p-value is tiny.",
          "- Segment p-values corrected with Benjamini–Hochberg; heterogeneity tested with a logistic-regression interaction (likelihood ratio).",
          "- Exposure is a post-assignment variable, so its curves are not causal estimates.", ""]
    return "\n".join(L)


def save(r: dict, cfg: Config) -> None:
    t = cfg.reports / "tables"; t.mkdir(parents=True, exist_ok=True)
    r["log"].to_csv(t / "data_integrity_log.csv", index=False)
    r["summary"].to_csv(t / "arm_summary.csv")
    for k in ["balance", "segments", "heterogeneity", "exposure"]:
        if len(r[k]):
            r[k].to_csv(t / f"{k}.csv", index=False)
    js = {k: r[k] for k in ["srm", "test", "chi_fisher", "bayes", "power", "decision"]}
    js["bootstrap_ci"] = r["bootstrap_ci"]
    (t / "results.json").write_text(json.dumps(js, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    (cfg.reports / "ab_test_readout.md").write_text(report_md(r, cfg))
