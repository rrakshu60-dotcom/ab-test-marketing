"""Readout figures: interval plots (not bar-only), segment forest plot, exposure curves. Validated palette."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402
import numpy as np  # noqa: E402

CTRL, TREAT, TEXT, MUTED, GRID = "#666666", "#257de0", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlesize": 12, "axes.titlecolor": TEXT})


def _save(fig, p):
    fig.tight_layout(); fig.savefig(p, dpi=150, facecolor="white"); plt.close(fig); return str(p)


def build(r, cfg):
    out = cfg.reports / "figures"; out.mkdir(parents=True, exist_ok=True)
    g, s, paths = cfg.s["groups"], r["summary"], []
    z = 1.96
    # 1. conversion rate per arm with 95% CI (dot + interval, zero-based)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for i, (arm, col) in enumerate([("control", CTRL), ("treatment", TREAT)]):
        p, n = s.loc[arm, "rate"], s.loc[arm, "users"]
        e = z * np.sqrt(p * (1 - p) / n)
        ax.errorbar(p, i, xerr=e, fmt="o", color=col, ms=9, capsize=5, lw=2)
        ax.text(p + e + 0.0004, i, f"{p:.2%}  (n={int(n):,})", va="center", color=TEXT)
    ax.set_yticks([0, 1], [f"control · {g['control']}", f"treatment · {g['treatment']}"]); ax.set_ylim(-.6, 1.6)
    ax.set_xlim(0, s.rate.max() * 1.45); ax.xaxis.set_major_formatter(mt.PercentFormatter(1, 1)); ax.grid(axis="x", color=GRID)
    t = r["test"]
    ax.set_title(f"Conversion rate with 95% CI — lift {t['rel_lift']:+.0%} ({r['decision']['verdict']})")
    paths.append(_save(fig, out / "01_conversion_ci.png"))

    # 2. segment forest plot
    seg = r["segments"]
    if len(seg):
        fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(seg) + 1.4))
        y = np.arange(len(seg))[::-1]
        cols = [TREAT if sgf else "#9c9c9c" for sgf in seg.significant_after_fdr]
        ax.hlines(y, seg.ci_low * 100, seg.ci_high * 100, color=cols, lw=2)
        ax.scatter(seg.abs_diff * 100, y, color=cols, s=36, zorder=3)
        ax.axvline(0, color=TEXT, lw=.8); ax.axvline(t["abs_diff"] * 100, color=TREAT, lw=1, ls="--")
        ax.set_yticks(y, [f"{a.replace('_', ' ')}: {b}" for a, b in zip(seg.segment, seg.level)], fontsize=8)
        ax.set_xlabel("Treatment − control (percentage points), 95% CI"); ax.grid(axis="x", color=GRID)
        ax.set_title("Lift by segment (blue = significant after BH-FDR; dashed = overall)")
        paths.append(_save(fig, out / "02_segment_forest.png"))

    # 3. exposure curves (two lines, one axis)
    ex = r["exposure"]
    if len(ex):
        fig, ax = plt.subplots(figsize=(7.5, 3.2))
        ax.plot(ex.median_exposure, ex.mean_control, "o-", color=CTRL, lw=2, label=f"control · {g['control']}")
        ax.plot(ex.median_exposure, ex.mean_treatment, "o-", color=TREAT, lw=2, label=f"treatment · {g['treatment']}")
        ax.set_xscale("log"); ax.yaxis.set_major_formatter(mt.PercentFormatter(1, 0)); ax.set_ylim(0, None)
        ax.set_xlabel("Median impressions in exposure decile (log scale)"); ax.grid(color=GRID); ax.legend(frameon=False)
        ax.set_title("Conversion by exposure decile (descriptive — exposure is post-assignment)")
        paths.append(_save(fig, out / "03_exposure_curve.png"))

    # 4. Bayesian posterior of relative lift
    rng = np.random.default_rng(cfg.design["random_seed"])
    kc, nc = s.loc["control", "conversions"], s.loc["control", "users"]; kt, nt = s.loc["treatment", "conversions"], s.loc["treatment", "users"]
    lift = rng.beta(1 + kt, 1 + nt - kt, 100_000) / rng.beta(1 + kc, 1 + nc - kc, 100_000) - 1
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    ax.hist(lift * 100, bins=120, color=TREAT, alpha=.85)
    ax.axvline(0, color=TEXT, lw=.8); ax.set_xlabel("Relative lift (%)"); ax.set_yticks([])
    ax.set_title(f"Posterior of relative lift — P(treatment better) = {r['bayes']['p_treatment_better']:.4f}")
    paths.append(_save(fig, out / "04_posterior_lift.png"))
    return paths
