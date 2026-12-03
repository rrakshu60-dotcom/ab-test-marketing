"""Generates + executes notebooks/ab_test_analysis.ipynb from the src/ modules."""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Marketing A/B test: do ads lift conversion vs a public-service announcement?\n"
       "Data: Kaggle `faviovaz/marketing-ab-testing` (588k users). All column names, group labels and thresholds come from `config/settings.json`."),
    code("import sys; sys.path.insert(0, '..')\nimport pandas as pd\nfrom IPython.display import Image, Markdown\n"
         "from src import config, analysis\ncfg = config.load()\nr = analysis.run(cfg)\nr['decision']"),
    md("## 1. Data integrity and randomisation checks\nRun **before** looking at the outcome: unit duplicates, cross-assignment, sample-ratio mismatch, balance."),
    code("r['log']"), code("r['srm']"), code("r['balance']"),
    md("## 2. Primary metric: conversion rate"),
    code("r['summary']"), code("pd.Series(r['test'])"), code("r['chi_fisher'], r['bootstrap_ci']"),
    code("Image('../reports/figures/01_conversion_ci.png')"),
    md("## 3. Bayesian view"), code("r['bayes']"), code("Image('../reports/figures/04_posterior_lift.png')"),
    md("## 4. Power / design\nMDE for this allocation, and how much traffic the 96/4 split costs compared with 50/50."),
    code("r['power']"),
    md("## 5. Segments with multiple-testing correction (exploratory: post-assignment attributes)"),
    code("r['segments']"), code("r['heterogeneity']"), code("Image('../reports/figures/02_segment_forest.png')"),
    md("## 6. Exposure (descriptive only)"), code("r['exposure']"), code("Image('../reports/figures/03_exposure_curve.png')"),
    md("## 7. Generated readout"), code("Markdown(analysis.report_md(r, cfg))"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
nbf.write(nb, HERE / "ab_test_analysis.ipynb"); print("notebook written")
