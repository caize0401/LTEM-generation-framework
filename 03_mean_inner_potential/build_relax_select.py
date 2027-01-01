# -*- coding: utf-8 -*-
"""从弛豫结果挑出收敛样品，写参数表，并生成 7 档内电势图像。"""

from __future__ import annotations

import csv
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import numbers

MUMX_DIR = Path(__file__).resolve().parent.parent / "02_mumax3_evolution"
sys.path.insert(0, str(MUMX_DIR))

from generate_ltem import (  # noqa: E402
    contrast_uint8,
    electrostatic_phase,
    load_table,
    propagate_defocus,
    save_gray,
)

REPO = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("LTEM_DATA_ROOT", str(REPO / "data")))
ROOT = DATA_ROOT / "simulated data"
SRC = ROOT / "relax_shape_1_1" / "relax"
DST = ROOT / "relax_shape_1_1" / "relax_select"
TABLE_SRC = ROOT / "relax_shape_1_1"
DATA = DST / "data"
OUT = DST / "images"

THICKNESS_NM = 10.0
CELL_NM = 2.0
BEAM_V = 200.0e3
DEFOCUS_NM = 100.0e3
CS_NM = 1.0e6
CC_NM = 5.0e6
THETA_C = 0.0
DEF_SPR_NM = 120.0

VOLTAGES = (0, 5, 10, 15, 20, 25, 30)
VOLTAGE_DIGIT = {0: "1", 5: "2", 10: "3", 15: "4", 20: "5", 25: "6", 30: "7"}
IMAGE_STEMS = ("domain", "infocus", "underfocus", "overfocus")
COPIED_STEMS = ("domain", "infocus")


def source_number(number: str) -> str:
    text = str(number).strip()
    return text[:9] + "1" + text[10:]


def voltage_number(number: str, volts: float) -> str:
    text = str(number).strip()
    return text[:9] + VOLTAGE_DIGIT[volts] + text[10:]


def converged_ids() -> list[str]:
    path = SRC / "metadata" / "samples.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    ids = [str(row["sample_id"]).strip() for row in rows if row.get("status") == "converged"]
    if not ids:
        raise SystemExit("没有收敛样品")
    for number in ids:
        quality = SRC / "data" / number / "quality.json"
        if not quality.is_file():
            raise SystemExit(f"缺少 {quality}")
        for name in (
            "images/domain.png",
            "images/infocus.png",
            "images/underfocus.png",
            "images/overfocus.png",
            "phase/phase_components.npz",
            "magnetization/plane_magnetization.npz",
            "magnetization/m000000.ovf",
        ):
            if not (SRC / "data" / number / name).is_file():
                raise SystemExit(f"{number} 缺少 {name}")
    return ids


def copy_selected(ids: list[str]) -> None:
    if DST.exists():
        shutil.rmtree(DST)
    DATA.mkdir(parents=True)
    for number in ids:
        shutil.copytree(SRC / "data" / number, DATA / number)
    meta = DST / "metadata"
    meta.mkdir(parents=True)
    rows = list(csv.DictReader((SRC / "metadata" / "samples.csv").open(encoding="utf-8-sig")))
    wanted = set(ids)
    kept = [row for row in rows if str(row["sample_id"]).strip() in wanted]
    with (meta / "samples.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(kept[0].keys()))
        writer.writeheader()
        writer.writerows(kept)
    print(f"已复制 {len(ids)} 组收敛结果到 {DATA}", flush=True)


def write_filtered_tables(ids: list[str]) -> None:
    wanted_by_voltage: dict[float, set[str]] = {}
    for volts in VOLTAGES:
        wanted_by_voltage[volts] = {voltage_number(number, volts) for number in ids}

    all_rows: list[list] = []
    headers = None
    for volts in VOLTAGES:
        src = TABLE_SRC / f"factor_LTEM_mumax3_InnerPotential{volts:g}.xlsx"
        wb = load_workbook(src, read_only=True, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        wb.close()
        if not rows:
            raise SystemExit(f"{src.name} 为空")
        header = [str(cell) if cell is not None else "" for cell in rows[0]]
        if "Number" not in header:
            raise SystemExit(f"{src.name} 没有 Number 列")
        number_index = header.index("Number")
        if headers is None:
            headers = header
        elif header != headers:
            raise SystemExit(f"{src.name} 表头与 0 V 表不一致")

        wanted = wanted_by_voltage[volts]
        selected = []
        for row in rows[1:]:
            number = str(row[number_index]).strip()
            if number in wanted:
                selected.append([("" if cell is None else cell) for cell in row])
        if len(selected) != len(wanted):
            raise SystemExit(
                f"{src.name}: 期望 {len(wanted)} 行，实际筛到 {len(selected)} 行"
            )

        out = DST / f"factor_LTEM_mumax3_InnerPotential{volts:g}.xlsx"
        book = Workbook()
        sheet = book.active
        sheet.title = "Sheet1"
        sheet.append(headers)
        for row in selected:
            sheet.append(row)
        for cell in sheet["A"]:
            cell.number_format = numbers.FORMAT_TEXT
        # force Number column as text
        for row_index in range(2, len(selected) + 2):
            cell = sheet.cell(row=row_index, column=number_index + 1)
            cell.value = str(cell.value)
            cell.number_format = "@"
        book.save(out)
        all_rows.extend(selected)
        print(f"写表 {out.name}，{len(selected)} 行", flush=True)

    out_all = DST / "factor_LTEM_mumax3_all.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.title = "Sheet1"
    sheet.append(headers)
    for row in all_rows:
        sheet.append(row)
    for row_index in range(2, len(all_rows) + 2):
        cell = sheet.cell(row=row_index, column=number_index + 1)
        cell.value = str(cell.value)
        cell.number_format = "@"
    book.save(out_all)
    print(f"写总表 {out_all.name}，{len(all_rows)} 行", flush=True)


def output_path(number: str, stem: str) -> Path:
    return OUT / f"{number}_{stem}.png"


def load_phase(number: str) -> tuple[np.ndarray, np.ndarray]:
    sample = DATA / number
    components = np.load(sample / "phase" / "phase_components.npz")
    plane = np.load(sample / "magnetization" / "plane_magnetization.npz")
    phase_b = np.asarray(components["phase_B"], dtype=np.float64)
    support = np.asarray(plane["support"]) > 0
    if phase_b.shape != support.shape:
        raise RuntimeError(f"{number} 的磁相位 {phase_b.shape} 与样品区域 {support.shape} 不一致")
    return phase_b, support


def render_defocus(phase_b: np.ndarray, support: np.ndarray, volts: float) -> tuple[np.ndarray, np.ndarray]:
    phase = phase_b + electrostatic_phase(support, volts, THICKNESS_NM, BEAM_V)
    under, over = propagate_defocus(
        phase, CELL_NM, DEFOCUS_NM, BEAM_V, CS_NM, CC_NM, THETA_C, DEF_SPR_NM
    )
    return contrast_uint8(under), contrast_uint8(over)


def render_images(ids: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"待处理 {len(ids)} 组，每组 7 个内电势、4 张图，输出 {OUT}", flush=True)
    started = time.perf_counter()
    for index, number in enumerate(ids, start=1):
        t0 = time.perf_counter()
        sample_images = DATA / number / "images"
        for stem in IMAGE_STEMS:
            src = sample_images / f"{stem}.png"
            if not src.is_file():
                raise FileNotFoundError(src)
            shutil.copyfile(src, output_path(number, stem))
        phase_b, support = load_phase(number)
        for volts in (5, 10, 15, 20, 25, 30):
            other = voltage_number(number, volts)
            for stem in COPIED_STEMS:
                shutil.copyfile(sample_images / f"{stem}.png", output_path(other, stem))
            under, over = render_defocus(phase_b, support, volts)
            save_gray(output_path(other, "underfocus"), under)
            save_gray(output_path(other, "overfocus"), over)
        print(
            f"[{index}/{len(ids)}] {number} 完成，用时 {time.perf_counter() - t0:.1f} s",
            flush=True,
        )
    total = time.perf_counter() - started
    expected = len(ids) * 7 * 4
    got = len(list(OUT.glob("*.png")))
    if got != expected:
        raise SystemExit(f"图像数量不对：期望 {expected}，实际 {got}")
    print(f"全部完成，{len(ids)} 组，墙钟 {total:.1f} s，图像 {got} 张在 {OUT}", flush=True)


def main() -> int:
    ids = converged_ids()
    print(f"收敛样品 {len(ids)} 个", flush=True)
    copy_selected(ids)
    write_filtered_tables(ids)
    render_images(ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
