"""Tests on a real stratified sample of the Kaggle file (data/sample). Statistical functions are cross-checked
against statsmodels/scipy reference implementations; config-driven behaviour is checked by editing config only."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest

from src import analysis, config, prepare, stats

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/sample/marketing_AB_sample.csv"


def make_cfg(tmp, edit=None):
    shutil.copytree(ROOT / "config", tmp / "config")
    s = json.loads((tmp / "config/settings.json").read_text())
    if edit:
        edit(s)
    (tmp / "config/settings.json").write_text(json.dumps(s))
    return config.load(tmp / "config", tmp)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    cfg = make_cfg(tmp_path_factory.mktemp("b"))
    return cfg, analysis.run(cfg, SAMPLE)


def test_ztest_matches_statsmodels(base):
    _, r = base
    s = r["summary"]
    z, p = proportions_ztest([s.loc["treatment", "conversions"], s.loc["control", "conversions"]],
                             [s.loc["treatment", "users"], s.loc["control", "users"]])
    assert r["test"]["z"] == pytest.approx(z) and r["test"]["p_value"] == pytest.approx(p)


def test_chi_square_equals_z_squared(base):
    _, r = base
    assert r["chi_fisher"]["chi2"] == pytest.approx(r["test"]["z"] ** 2)


def test_power_matches_statsmodels():
    res = stats.power_analysis(0.02, 0.025, 5000, 20000, 0.05, 0.8)
    h = proportion_effectsize(0.025, 0.02)
    assert res["achieved_power"] == pytest.approx(NormalIndPower().power(abs(h), 5000, 0.05, ratio=4))
    # MDE converted back to rates must reproduce the target power
    mde_h = proportion_effectsize(0.02 + res["mde_abs"], 0.02)
    assert NormalIndPower().power(abs(mde_h), 5000, 0.05, ratio=4) == pytest.approx(0.8, abs=1e-3)


def test_ci_contains_point_and_bootstrap_agrees(base):
    _, r = base
    t = r["test"]
    assert t["abs_ci"][0] < t["abs_diff"] < t["abs_ci"][1]
    assert r["bootstrap_ci"][0] == pytest.approx(t["abs_ci"][0], abs=0.002)


def test_srm_detects_broken_split(tmp_path):
    raw = pd.read_csv(SAMPLE, dtype=str, keep_default_na=False)
    ctrl = raw[raw["test group"] == "psa"]
    broken = pd.concat([raw[raw["test group"] == "ad"], ctrl.iloc[: len(ctrl) // 2]])   # lose half the control users
    p = tmp_path / "broken.csv"; broken.to_csv(p, index=False)
    r = analysis.run(make_cfg(tmp_path), p)
    assert r["srm"]["p_value"] < 0.001 and r["decision"]["verdict"].startswith("INVALID")


def test_renamed_columns_and_labels_via_config(tmp_path, base):
    _, r0 = base
    raw = pd.read_csv(SAMPLE, dtype=str, keep_default_na=False).rename(
        columns={"user id": "uid", "test group": "variant", "converted": "purchased"})
    raw["variant"] = raw.variant.map({"ad": "B", "psa": "A"})
    raw["purchased"] = raw.purchased.map({"True": "1", "False": "0"})
    p = tmp_path / "renamed.csv"; raw.to_csv(p, index=False)

    def edit(s):
        s["columns"].update(unit_id="uid", group="variant", outcome="purchased")
        s["groups"] = {"control": "A", "treatment": "B"}
    r = analysis.run(make_cfg(tmp_path, edit), p)
    assert r["test"]["abs_diff"] == pytest.approx(r0["test"]["abs_diff"])


def test_optional_columns_may_be_absent(tmp_path):
    raw = pd.read_csv(SAMPLE, dtype=str, keep_default_na=False)[["user id", "test group", "converted"]]
    p = tmp_path / "min.csv"; raw.to_csv(p, index=False)
    r = analysis.run(make_cfg(tmp_path), p)
    assert r["segments"].empty and r["exposure"].empty and r["decision"]["verdict"]


def test_missing_required_column(tmp_path):
    raw = pd.read_csv(SAMPLE, dtype=str, keep_default_na=False).drop(columns=["converted"])
    p = tmp_path / "bad.csv"; raw.to_csv(p, index=False)
    with pytest.raises(prepare.SchemaError):
        analysis.run(make_cfg(tmp_path), p)


def test_contaminated_and_duplicate_units_removed(tmp_path):
    raw = pd.read_csv(SAMPLE, dtype=str, keep_default_na=False)
    dup = raw.iloc[:5].copy()
    cross = raw[raw["test group"] == "ad"].iloc[:3].copy(); cross["test group"] = "psa"
    p = tmp_path / "dirty.csv"; pd.concat([raw, dup, cross]).to_csv(p, index=False)
    df, log = prepare.prepare(prepare.load_raw(make_cfg(tmp_path), p), make_cfg(tmp_path / "x"))
    lg = log.set_index("check").rows
    assert lg["duplicate unit rows (same group)"] == 5 and lg["units assigned to BOTH groups"] == 3
    assert df.unit_id.is_unique


def test_bh_fdr_applied(base):
    _, r = base
    seg = r["segments"]
    assert (seg.p_adjusted >= seg.p_value - 1e-12).all()


def test_bayes_probability_consistent_with_direction(base):
    _, r = base
    assert (r["bayes"]["p_treatment_better"] > 0.5) == (r["test"]["abs_diff"] > 0)


def test_report_renders(base):
    cfg, r = base
    md = analysis.report_md(r, cfg)
    assert "## Decision" in md and "Sample-ratio mismatch" in md and np.isfinite(r["power"]["mde_abs"])
