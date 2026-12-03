"""Loads config/settings.json. Every column name, group label, threshold and bin lives there."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    s: dict
    root: Path

    @property
    def raw_path(self) -> Path:
        return self.root / self.s["source"]["raw_dir"] / self.s["source"]["file"]

    @property
    def design(self) -> dict:
        return self.s["design"]

    @property
    def reports(self) -> Path:
        return self.root / "reports"


def load(config_dir=None, root=None) -> Config:
    d = Path(config_dir or ROOT / "config")
    return Config(json.loads((d / "settings.json").read_text()), Path(root or d.parent))
