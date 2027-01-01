# -*- coding: utf-8 -*-
"""Split 5 LLG simulated-image folders into train/val/test index files.

Grouping rule:
- Filename prefix is an 11-digit ID, e.g. 11111111111_domain.png
- Same ID (4 image types) stays in one split
- IDs that differ only at digit 10 (inner potential 1-7) stay in one split
- One group = 7 IDs x 4 image types = 28 images

Split unit is the group. Ratios: train 85%, val 5%, test 10%.
"""
from __future__ import annotations

import csv
import os
import random
from collections import defaultdict
from pathlib import Path

DATA_ROOT = Path(os.environ.get("LTEM_DATA_ROOT", str(Path(__file__).resolve().parents[2] / "data"))) / "simulated data"
OUT_DIR = Path(__file__).resolve().parent
FOLDERS = [
    "LLG_shape_1_1",
    "LLG_shape_1_2",
    "LLG_shape_2_1",
    "LLG_shape_2_2",
    "LLG_shape_3_x",
]
IMAGE_SUFFIXES = ("_domain.png", "_infocus.png", "_overfocus.png", "_underfocus.png")
SEED = 20261221
TRAIN_RATIO = 0.85
VAL_RATIO = 0.05
TEST_RATIO = 0.10


def images_dir(folder: str) -> Path:
    return DATA_ROOT / folder / "llg" / "images"


def group_id_of(sample_id: str) -> str:
    if len(sample_id) != 11 or not sample_id.isdigit():
        raise ValueError(f"unexpected id: {sample_id}")
    return sample_id[:9] + "x" + sample_id[10:]


def collect_ids(folder: str) -> dict[str, set[str]]:
    img_dir = images_dir(folder)
    id_types: dict[str, set[str]] = defaultdict(set)
    for entry in os.scandir(img_dir):
        if not entry.is_file():
            continue
        name = entry.name
        matched = None
        for suf in IMAGE_SUFFIXES:
            if name.endswith(suf):
                matched = suf
                break
        if matched is None:
            raise RuntimeError(f"unexpected file in {img_dir}: {name}")
        sample_id = name[: -len(matched)]
        id_types[sample_id].add(matched)
    incomplete = [sid for sid, types in id_types.items() if len(types) != 4]
    if incomplete:
        raise RuntimeError(f"{folder}: {len(incomplete)} ids missing image types, e.g. {incomplete[:5]}")
    return id_types


def split_groups(group_ids: list[str], seed: int) -> dict[str, str]:
    groups = sorted(group_ids)
    rng = random.Random(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_val = int(round(n * VAL_RATIO))
    n_test = int(round(n * TEST_RATIO))
    n_train = n - n_val - n_test
    assignment = {}
    for g in groups[:n_train]:
        assignment[g] = "train"
    for g in groups[n_train : n_train + n_val]:
        assignment[g] = "val"
    for g in groups[n_train + n_val :]:
        assignment[g] = "test"
    if len(assignment) != n:
        raise RuntimeError("split assignment size mismatch")
    return assignment


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged_rows: list[dict] = []
    summary_lines = [
        "LLG simulated data split summary",
        "=" * 60,
        f"data_root: {DATA_ROOT}",
        f"seed: {SEED}",
        "ratios: train=85%, val=5%, test=10%  (split unit = group)",
        "group rule: 11-digit ID; digit 10 is inner potential (1-7);",
        "            same group shares digits 1-9 and 11; 7 IDs x 4 types = 28 images",
        "-" * 60,
    ]

    per_fields = ["id", "group_id", "inner_potential_digit", "split"]
    all_fields = ["dataset", "images_dir", "id", "group_id", "inner_potential_digit", "split"]

    for i, folder in enumerate(FOLDERS):
        id_types = collect_ids(folder)
        groups: dict[str, list[str]] = defaultdict(list)
        for sample_id in id_types:
            groups[group_id_of(sample_id)].append(sample_id)
        bad = {g: ids for g, ids in groups.items() if len(ids) != 7}
        if bad:
            example = next(iter(bad.items()))
            raise RuntimeError(f"{folder}: incomplete groups, e.g. {example}")

        assignment = split_groups(list(groups), seed=SEED + i)
        rows = []
        for sample_id in sorted(id_types):
            gid = group_id_of(sample_id)
            split = assignment[gid]
            row = {
                "id": sample_id,
                "group_id": gid,
                "inner_potential_digit": sample_id[9],
                "split": split,
            }
            rows.append(row)
            merged_rows.append(
                {
                    "dataset": folder,
                    "images_dir": str(images_dir(folder)),
                    **row,
                }
            )

        out_csv = OUT_DIR / f"{folder}_split.csv"
        write_csv(out_csv, per_fields, rows)

        n_ids = len(rows)
        counts = {s: sum(1 for r in rows if r["split"] == s) for s in ("train", "val", "test")}
        gcounts = {
            s: sum(1 for g, sp in assignment.items() if sp == s) for s in ("train", "val", "test")
        }
        summary_lines.append(f"{folder}")
        summary_lines.append(f"  images_dir: {images_dir(folder)}")
        summary_lines.append(f"  record: {out_csv.name}")
        summary_lines.append(
            f"  groups: total={len(groups)} train={gcounts['train']} val={gcounts['val']} test={gcounts['test']}"
        )
        summary_lines.append(
            f"  ids:    total={n_ids} train={counts['train']} val={counts['val']} test={counts['test']}"
        )
        summary_lines.append(
            f"  images: total={n_ids * 4} train={counts['train'] * 4} val={counts['val'] * 4} test={counts['test'] * 4}"
        )
        summary_lines.append(
            "  id_ratio: "
            f"train={counts['train'] / n_ids:.4%} val={counts['val'] / n_ids:.4%} test={counts['test'] / n_ids:.4%}"
        )
        print(f"{folder}: wrote {out_csv}  ids={n_ids}", flush=True)

    merged_rows.sort(key=lambda r: (r["dataset"], r["id"]))
    merged_csv = OUT_DIR / "all_LLG_split.csv"
    write_csv(merged_csv, all_fields, merged_rows)

    n_all = len(merged_rows)
    all_counts = {s: sum(1 for r in merged_rows if r["split"] == s) for s in ("train", "val", "test")}
    summary_lines.append("-" * 60)
    summary_lines.append("ALL")
    summary_lines.append(f"  record: {merged_csv.name}")
    summary_lines.append(
        f"  ids:    total={n_all} train={all_counts['train']} val={all_counts['val']} test={all_counts['test']}"
    )
    summary_lines.append(
        f"  images: total={n_all * 4} train={all_counts['train'] * 4} val={all_counts['val'] * 4} test={all_counts['test'] * 4}"
    )
    summary_lines.append(
        "  id_ratio: "
        f"train={all_counts['train'] / n_all:.4%} val={all_counts['val'] / n_all:.4%} test={all_counts['test'] / n_all:.4%}"
    )
    summary_lines.append("-" * 60)
    summary_lines.append("CSV columns:")
    summary_lines.append("  per-dataset: id, group_id, inner_potential_digit, split")
    summary_lines.append("  merged: dataset, images_dir, id, group_id, inner_potential_digit, split")
    summary_lines.append("Image files for one id:")
    summary_lines.append("  {images_dir}/{id}_domain.png")
    summary_lines.append("  {images_dir}/{id}_infocus.png")
    summary_lines.append("  {images_dir}/{id}_overfocus.png")
    summary_lines.append("  {images_dir}/{id}_underfocus.png")

    summary_path = OUT_DIR / "split_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"wrote {merged_csv}  ids={n_all}", flush=True)
    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
