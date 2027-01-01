# -*- coding: utf-8 -*-
"""Merge 5 LLG magnetic-parameter Excel files into raw and standardized tables."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

DATA_ROOT = Path(os.environ.get("LTEM_DATA_ROOT", str(Path(__file__).resolve().parents[2] / "data"))) / "simulated data"
SPLIT_CSV = Path(__file__).resolve().parent / "all_LLG_split.csv"
OUT_DIR = Path(__file__).resolve().parent

XLSX_FILES = {
    "LLG_shape_1_1": DATA_ROOT / "LLG_shape_1_1" / "factor_LTEM_mumax3_1_1.xlsx",
    "LLG_shape_1_2": DATA_ROOT / "LLG_shape_1_2" / "factor_LTEM_mumax3_1_2.xlsx",
    "LLG_shape_2_1": DATA_ROOT / "LLG_shape_2_1" / "factor_LTEM_mumax3_2_1.xlsx",
    "LLG_shape_2_2": DATA_ROOT / "LLG_shape_2_2" / "factor_LTEM_mumax3_2_2.xlsx",
    "LLG_shape_3_x": DATA_ROOT / "LLG_shape_3_x" / "factor_LTEM_mumax3_3_x.xlsx",
}

REG_COLS = ["Ms", "K", "A", "DMI", "alpha", "InnerPotential"]
CLS_COLS = ["K_vector", "DMI type"]
KEEP_TEXT = ["Shape", "Shaperation"]


def minmax(series: pd.Series, vmin: float, vmax: float) -> pd.Series:
    if vmax == vmin:
        return pd.Series(0.0, index=series.index)
    return (series.astype(float) - vmin) / (vmax - vmin)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(SPLIT_CSV, dtype={"id": str})
    split["id"] = split["id"].astype(str)

    parts = []
    for dataset, path in XLSX_FILES.items():
        df = pd.read_excel(path)
        df["Number"] = df["Number"].astype(str)
        df.insert(0, "dataset", dataset)
        parts.append(df)
    raw = pd.concat(parts, ignore_index=True)
    raw = raw.merge(
        split[["dataset", "id", "split", "images_dir", "group_id"]],
        left_on=["dataset", "Number"],
        right_on=["dataset", "id"],
        how="left",
        validate="one_to_one",
    )
    if raw["split"].isna().any():
        raise RuntimeError(f"{int(raw['split'].isna().sum())} rows missing split labels")
    raw = raw.drop(columns=["id"])
    raw = raw.sort_values(["dataset", "Number"]).reset_index(drop=True)

    raw_path = OUT_DIR / "magnetic_params_raw.csv"
    raw.to_csv(raw_path, index=False, encoding="utf-8")

    stats_lines = [
        "Magnetic parameter standardization",
        "=" * 60,
        "K_vector / DMI type: one-hot",
        "Ms, K, A, DMI, alpha, InnerPotential: min-max over the full merged table",
        "Shape / Shaperation: kept as original labels (categorical, not regression targets)",
        "If max==min, normalized value is 0",
        "-" * 60,
    ]
    norm = raw[["dataset", "Number", "group_id", "split", "images_dir"]].copy()
    for col in REG_COLS:
        vmin = float(raw[col].min())
        vmax = float(raw[col].max())
        norm[col] = minmax(raw[col], vmin, vmax)
        stats_lines.append(f"{col}: min={vmin} max={vmax}")

    for col in KEEP_TEXT:
        norm[col] = raw[col]

    k_dummies = pd.get_dummies(raw["K_vector"], prefix="K_vector")
    dmi_dummies = pd.get_dummies(raw["DMI type"], prefix="DMI_type")
    # stable column order
    k_order = [f"K_vector_{v}" for v in ["(0, 0, 1)", "(0, 1, 0)", "(0, 1, 1)"]]
    dmi_order = ["DMI_type_Bulk", "DMI_type_Surface"]
    for c in k_order + dmi_order:
        if c not in list(k_dummies.columns) + list(dmi_dummies.columns):
            raise RuntimeError(f"missing one-hot column {c}")
    norm = pd.concat([norm, k_dummies[k_order], dmi_dummies[dmi_order]], axis=1)
    # keep original class labels for readability
    norm["K_vector"] = raw["K_vector"]
    norm["DMI type"] = raw["DMI type"]

    norm_path = OUT_DIR / "magnetic_params_norm.csv"
    norm.to_csv(norm_path, index=False, encoding="utf-8")

    stats_lines.append("-" * 60)
    stats_lines.append(f"raw rows: {len(raw)} -> {raw_path.name}")
    stats_lines.append(f"norm rows: {len(norm)} -> {norm_path.name}")
    stats_lines.append("one-hot columns: " + ", ".join(k_order + dmi_order))
    stats_path = OUT_DIR / "norm_stats.txt"
    stats_path.write_text("\n".join(stats_lines) + "\n", encoding="utf-8")
    print(f"wrote {raw_path} rows={len(raw)}")
    print(f"wrote {norm_path} rows={len(norm)}")
    print(f"wrote {stats_path}")


if __name__ == "__main__":
    main()
