# -*- coding: utf-8 -*-
"""把 3:2 样品、内电势 0 V 的四张图导出，并补上其他内电势的成像。

domain、infocus、underfocus、overfocus 从对应数据集的 llg/data 复制出来，
文件名改成编号_原文件名。5、10、15、20、25、30 V 不再跑 Mumax：
磁畴图和正焦图与 0 V 相同，欠焦和过焦用已保存的磁相位加上对应静电相位重新传播。
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

MUMX_DIR = Path(__file__).resolve().parent.parent / "02_mumax3_evolution"
sys.path.insert(0, str(MUMX_DIR))

from generate_ltem import (  # noqa: E402
    contrast_uint8,
    electrostatic_phase,
    load_table,
    propagate_defocus,
    save_gray,
)

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DATA_ROOT = Path(os.environ.get("LTEM_DATA_ROOT", str(REPO / "data")))
DATASETS = {
    "LLG_shape_1_2": {"shape_digit": "1", "shape": "Rectangle"},
    "LLG_shape_2_2": {"shape_digit": "2", "shape": "Cylinder"},
}

THICKNESS_NM = 10.0
CELL_NM = 2.0
BEAM_V = 200.0e3
DEFOCUS_NM = 100.0e3
CS_NM = 1.0e6
CC_NM = 5.0e6
THETA_C = 0.0
DEF_SPR_NM = 120.0

VOLTAGE_DIGIT = {0: "1", 5: "2", 10: "3", 15: "4", 20: "5", 25: "6", 30: "7"}
IMAGE_STEMS = ("domain", "infocus", "underfocus", "overfocus")
COPIED_STEMS = ("domain", "infocus")


def source_number(number: str) -> str:
    """磁矩存放在第 10 位为 1 的目录里。"""
    text = str(number).strip()
    return text[:9] + "1" + text[10:]


def copy_png(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def render_defocus(phase_b: np.ndarray, support: np.ndarray, volts: float) -> tuple[np.ndarray, np.ndarray]:
    phase = phase_b + electrostatic_phase(support, volts, THICKNESS_NM, BEAM_V)
    under, over = propagate_defocus(
        phase, CELL_NM, DEFOCUS_NM, BEAM_V, CS_NM, CC_NM, THETA_C, DEF_SPR_NM
    )
    return contrast_uint8(under), contrast_uint8(over)


def load_phase(data: Path, number: str) -> tuple[np.ndarray, np.ndarray]:
    sample = data / number
    components = np.load(sample / "phase" / "phase_components.npz")
    plane = np.load(sample / "magnetization" / "plane_magnetization.npz")
    phase_b = np.asarray(components["phase_B"], dtype=np.float64)
    support = np.asarray(plane["support"]) > 0
    if phase_b.shape != support.shape:
        raise RuntimeError(f"{number} 的磁相位 {phase_b.shape} 与样品区域 {support.shape} 不一致")
    return phase_b, support


def check_row(record: dict, volts: float, spec: dict) -> str:
    number = str(record["Number"]).strip()
    digit = VOLTAGE_DIGIT[volts]
    if len(number) != 11 or not number.isdigit():
        return f"{number} 不是 11 位数字"
    if number[5] != spec["shape_digit"] or number[6:9] != "211" or number[9] != digit:
        return f"{number} 与 {spec['shape']}、3:2、InnerPotential={volts:g} V 不一致"
    if float(record["InnerPotential"]) != float(volts):
        return f"{number} 的 InnerPotential 是 {record['InnerPotential']}，应为 {volts:g}"
    if str(record["Shape"]).strip() != spec["shape"] or str(record["Shaperation"]).strip() != "3:2":
        return f"{number} 不是 3:2 {spec['shape']}"
    return ""


def rows_for_voltage(table_dir: Path, volts: float, spec: dict) -> list[dict]:
    path = table_dir / f"factor_LTEM_mumax3_InnerPotential{volts:g}.xlsx"
    records = load_table(path)
    for record in records:
        record["Number"] = str(record["Number"]).strip()
        reason = check_row(record, volts, spec)
        if reason:
            raise ValueError(f"{path.name}: {reason}")
    return records


def selected(records: list[dict], numbers: list[str] | None) -> list[dict]:
    if not numbers:
        return records
    wanted = {source_number(number) for number in numbers}
    found = {str(record["Number"]) for record in records}
    missing = sorted(wanted - found)
    if missing:
        raise ValueError("参数表中没有这些 0 V 编号: " + ", ".join(missing))
    return [record for record in records if str(record["Number"]) in wanted]


def export_sample(data: Path, out: Path, record: dict, variants: list[dict]) -> None:
    number = str(record["Number"])
    sample_images = data / number / "images"
    for stem in IMAGE_STEMS:
        src = sample_images / f"{stem}.png"
        if not src.is_file():
            raise FileNotFoundError(f"缺少 {src}")
        copy_png(src, out / f"{number}_{stem}.png")
    phase_b, support = load_phase(data, number)
    for variant in variants:
        other = str(variant["Number"])
        volts = float(variant["InnerPotential"])
        for stem in COPIED_STEMS:
            copy_png(sample_images / f"{stem}.png", out / f"{other}_{stem}.png")
        under, over = render_defocus(phase_b, support, volts)
        save_gray(out / f"{other}_underfocus.png", under)
        save_gray(out / f"{other}_overfocus.png", over)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=sorted(DATASETS))
    parser.add_argument("--numbers", nargs="*", default=None, help="只处理这些编号；可写 0 V 编号或其他内电势编号")
    args = parser.parse_args(argv)
    spec = DATASETS[args.dataset]
    dataset = DATA_ROOT / "simulated data" / args.dataset
    data = dataset / "llg" / "data"
    out = dataset / "llg" / "images"
    base_rows = selected(rows_for_voltage(dataset, 0, spec), args.numbers)
    base_by = {str(record["Number"]): record for record in base_rows}
    grouped: dict[str, list[dict]] = {number: [] for number in base_by}
    same_columns = ("Ms", "K", "A", "DMI", "K_vector", "Shape", "Shaperation", "alpha", "DMI type")
    for volts in (5, 10, 15, 20, 25, 30):
        for record in rows_for_voltage(dataset, volts, spec):
            key = source_number(str(record["Number"]))
            base = base_by.get(key)
            if base is None:
                continue
            for key_name in same_columns:
                if str(record[key_name]).strip() != str(base[key_name]).strip():
                    raise ValueError(f"{record['Number']} 的 {key_name} 与 0 V 的 {key} 不一致")
            grouped[key].append(record)
    for number, variants in grouped.items():
        if len(variants) != 6:
            raise RuntimeError(f"{number} 应有 6 个其他内电势，实际 {len(variants)}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"待处理 {len(base_rows)} 组，每组 7 个内电势、4 张图，输出 {out}", flush=True)
    started = time.perf_counter()
    for index, record in enumerate(base_rows, start=1):
        number = str(record["Number"])
        t0 = time.perf_counter()
        export_sample(data, out, record, grouped[number])
        elapsed = time.perf_counter() - t0
        print(f"[{index}/{len(base_rows)}] {number} 完成，用时 {elapsed:.1f} s", flush=True)
    total = time.perf_counter() - started
    print(f"全部完成，{len(base_rows)} 组，墙钟 {total:.1f} s，图像在 {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
