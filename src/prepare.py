"""Load + validate experiment data: map columns, normalise outcome, check randomisation-unit integrity."""
from __future__ import annotations

import pandas as pd

from .config import Config


class SchemaError(ValueError):
    pass


def load_raw(cfg: Config, path=None) -> pd.DataFrame:
    return pd.read_csv(path or cfg.raw_path, dtype=str, keep_default_na=False, encoding=cfg.s["source"].get("encoding", "utf-8"))


def prepare(raw: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    c = cfg.s["columns"]
    mapping = {c["unit_id"]: "unit_id", c["group"]: "group_raw", c["outcome"]: "outcome_raw"}
    if c.get("exposure"):
        mapping[c["exposure"]] = "exposure"
    mapping.update({src: name for name, src in c.get("segments", {}).items()})
    raw = raw.rename(columns=lambda x: x.strip())
    required = [c["unit_id"], c["group"], c["outcome"]]
    missing = [k for k in required if k not in raw.columns]
    if missing:
        raise SchemaError(f"required columns missing: {missing} — update config/settings.json → columns")
    optional_missing = [k for k in mapping if k not in raw.columns]
    df = raw[[k for k in mapping if k in raw.columns]].rename(columns=mapping)
    log = [("rows read", len(raw), "")]
    if optional_missing:
        log.append(("optional columns absent", len(optional_missing), ", ".join(optional_missing)))

    # group labels -> control / treatment (anything else is dropped and logged)
    g = cfg.s["groups"]
    inv = {str(g["control"]).strip().lower(): "control", str(g["treatment"]).strip().lower(): "treatment"}
    df["group"] = df.group_raw.str.strip().str.lower().map(inv)
    bad = df.group.isna()
    log.append(("rows with unknown group label", int(bad.sum()), ", ".join(sorted(df.loc[bad, "group_raw"].unique()[:5]))))
    if (~bad).sum() == 0 or df.loc[~bad, "group"].nunique() < 2:
        raise SchemaError(f"need both groups {g} in column '{c['group']}'; found {sorted(df.group_raw.unique()[:10])}")
    df = df[~bad]

    # outcome -> 0/1
    t = {v.lower() for v in cfg.s["outcome_true_values"]}; f = {v.lower() for v in cfg.s["outcome_false_values"]}
    o = df.outcome_raw.str.strip().str.lower()
    df["converted"] = o.map(lambda v: 1 if v in t else 0 if v in f else None)
    bad = df.converted.isna()
    log.append(("rows with unparseable outcome", int(bad.sum()), ", ".join(sorted(o[bad].unique()[:5]))))
    df = df[~bad].astype({"converted": int})

    # unit integrity
    dup = df.duplicated(["unit_id", "group"], keep="first")
    log.append(("duplicate unit rows (same group)", int(dup.sum()), "kept first"))
    df = df[~dup]
    multi = df.groupby("unit_id").group.nunique()
    cross = multi[multi > 1].index
    log.append(("units assigned to BOTH groups", len(cross), "removed (contaminated)"))
    df = df[~df.unit_id.isin(cross)]

    if "exposure" in df:
        df["exposure"] = pd.to_numeric(df.exposure, errors="coerce")
        neg = df.exposure < 0
        log.append(("negative/unparseable exposure", int(neg.sum() + df.exposure.isna().sum()), "set to null"))
        df.loc[neg, "exposure"] = None
    seg = cfg.s.get("segments", {})
    for name, spec in seg.get("numeric_bins", {}).items():
        if name in df:
            df[name] = pd.cut(pd.to_numeric(df[name], errors="coerce"), spec["edges"], labels=spec["labels"], right=False)
    for name, order in seg.get("ordered_levels", {}).items():
        if name in df:
            df[name] = pd.Categorical(df[name].str.strip(), categories=order, ordered=True)
    log.append(("rows analysed", len(df), ""))
    return df.drop(columns=["group_raw", "outcome_raw"]).reset_index(drop=True), pd.DataFrame(log, columns=["check", "rows", "detail"])
