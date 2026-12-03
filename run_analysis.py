"""python run_analysis.py [--download] [--input PATH] [--config-dir DIR]"""
import argparse
import subprocess
import sys

from src import analysis, config, figures

p = argparse.ArgumentParser(); p.add_argument("--input"); p.add_argument("--config-dir"); p.add_argument("--download", action="store_true")
a = p.parse_args()
cfg = config.load(a.config_dir)
if a.download:
    subprocess.run([sys.executable, "scripts/kaggle_download.py", "--config", str(cfg.root / "config/settings.json")], check=True)
r = analysis.run(cfg, a.input)
analysis.save(r, cfg); figures.build(r, cfg)
print(f"Decision: {r['decision']['verdict']} — {r['decision']['reason']}\nReport: {cfg.reports / 'ab_test_readout.md'}")
