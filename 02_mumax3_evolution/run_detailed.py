# -*- coding: utf-8 -*-
"""按 Benchmark 参数表生成 LTEM 全流程，网格和成像与 detailed_process_2 相同。

默认用 Mumax 的 relax()。run_llg.py 会把 SOLVER 改成 llg，改为直接积分
Landau–Lifshitz–Gilbert 方程。两种结果分开放，一次只算一个样品。
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

MUMX_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MUMX_DIR))

from generate_ltem import (  # noqa: E402
    COLOR_GAMMA_CAP,
    COLOR_GAMMA_HI,
    COLOR_GAMMA_LO,
    COLOR_VALUE_TARGET,
    DISPLAY_BACKGROUND,
    DISPLAY_STD,
    MUMAX_DEFAULT,
    crop_to_sample,
    load_table,
    mask_iou,
    ms_to_gauss,
    pad_to_canvas,
    read_magnetization,
    save_gray,
    save_rgb,
    shape_cells,
    simulate_images,
    write_mx3,
)

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
BENCH = REPO / "outputs" / "mumax3_evolution"
TABLE_DEFAULT = REPO / "01_preprocessing" / "tables" / "factor_table_test_data.xlsx"
SOLVER = "relax"
LLG_TIME_S = 1.2e-9
DATA = BENCH / SOLVER / "data"
METADATA = BENCH / SOLVER / "metadata"
CACHE_ROOT = BENCH / SOLVER / "_cache"
DATASET_ROOT = Path(__file__).resolve().parent.parent / "data" / "test_data"

CELL_NM = 2.0
GRID = 256
NZ = 1
THICKNESS_NM = 10.0
CANVAS = 256
BEAM_KV = 200.0
DEFOCUS_UM = 100.0
CS_MM = 1.0
CC_MM = 5.0
THETA_MRAD = 0.0
DEF_SPR_NM = 120.0
TORQUE_THRESHOLD = 1e-2
TIMEOUT_S = 600.0
PORT = 35410
IOU_FLAG = 0.98

MS_LEVELS = {
    "1": 34000,
    "2": 85000,
    "3": 170000,
    "4": 340000,
    "5": 850000,
    "6": 1700000,
}
K_LEVELS = {
    "1": -100000,
    "2": -50000,
    "3": -20000,
    "4": 0,
    "5": 20000,
    "6": 50000,
    "7": 100000,
    "8": 500000,
}
KVEC_LEVELS = {"1": "(0, 0, 1)", "2": "(0, 1, 0)", "3": "(0, 1, 1)"}
A_LEVELS = {"1": 5e-12, "2": 1e-11, "3": 2e-11}
DMI_LEVELS = {"1": 0.0, "2": 0.0005, "3": 0.001, "4": 0.005}
SHAPE_LEVELS = {"1": "Rectangle"}
RATIO_LEVELS = {"1": "1:1"}
V0_LEVELS = {"1": 0}
DMITYPE_LEVELS = {"1": "Bulk", "2": "Surface"}


def magnetic_seed(number: str) -> int:
    """随机种子忽略内电势。第 10 位固定为 1，其余位保持原编号。"""
    text = str(number).strip()
    base = text[:9] + "1" + text[10:]
    return int(base) % (2**31 - 1) or 1


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def close_number(left, right) -> bool:
    return bool(np.isclose(float(left), float(right), rtol=0, atol=1e-15))


def check_record(record: dict) -> str:
    """确认这一行和 11 位编号一致。不一致时返回原因。"""
    number = str(record["Number"])
    if len(number) != 11 or not number.isdigit():
        return f"{number} 不是 11 位数字"
    if number[5:10] != "11111":
        return f"{number} 的第 6 到第 10 位应为 11111"
    expected = {
        "Ms": MS_LEVELS.get(number[0]),
        "K": K_LEVELS.get(number[1]),
        "K_vector": KVEC_LEVELS.get(number[2]),
        "A": A_LEVELS.get(number[3]),
        "DMI": DMI_LEVELS.get(number[4]),
        "Shape": SHAPE_LEVELS.get(number[5]),
        "Shaperation": RATIO_LEVELS.get(number[6]),
        "InnerPotential": V0_LEVELS.get(number[9]),
        "DMI type": DMITYPE_LEVELS.get(number[10]),
    }
    if any(value is None for value in expected.values()):
        return f"{number} 有编号位超出本表水平"
    for key in ("Ms", "K", "A", "DMI", "InnerPotential"):
        if not close_number(record[key], expected[key]):
            return f"{number} 的 {key} 是 {record[key]}，编号对应 {expected[key]}"
    for key in ("K_vector", "Shape", "Shaperation", "DMI type"):
        if str(record[key]).strip() != expected[key]:
            return f"{number} 的 {key} 是 {record[key]}，编号对应 {expected[key]}"
    if not close_number(record["alpha"], 1):
        return f"{number} 的 alpha 应为 1"
    return ""


def parameter_record(record: dict) -> dict:
    number = str(record["Number"])
    ny, nx = shape_cells(str(record["Shaperation"]))
    return {
        "sample_id": number,
        "parameter_number": number,
        "number_length": 11,
        "fixed_digits_6_to_10": number[5:10],
        "parameters": {
            "Ms_A_per_m": float(record["Ms"]),
            "K_J_per_m3": float(record["K"]),
            "K_vector": str(record["K_vector"]).strip(),
            "A_J_per_m": float(record["A"]),
            "DMI_J_per_m2": float(record["DMI"]),
            "Shape": str(record["Shape"]).strip(),
            "Shaperation": str(record["Shaperation"]).strip(),
            "alpha": float(record["alpha"]),
            "InnerPotential_V": float(record["InnerPotential"]),
            "DMI_type": str(record["DMI type"]).strip(),
        },
        "geometry": {
            "grid_cells": [GRID, GRID, NZ],
            "cell_size_nm": [CELL_NM, CELL_NM, CELL_NM],
            "sample_cells_ny_nx": [ny, nx],
            "sample_size_nm": [ny * CELL_NM, nx * CELL_NM],
            "shape": str(record["Shape"]).strip(),
            "aspect_ratio": str(record["Shaperation"]).strip(),
            "canvas_px": CANVAS,
            "phase_thickness_nm": THICKNESS_NM,
            "geometry_shift_nm": [-0.5 * CELL_NM, -0.5 * CELL_NM, 0],
        },
        "random_seed": magnetic_seed(number),
        "random_seed_note": "编号第 10 位内电势固定为 1 后再取 mod (2^31-1)。本表第 10 位都是 1。",
        "solver": SOLVER,
        "evolution": (
            "Mumax relax()，进动关闭，力矩低于 1e-2 T 后停止"
            if SOLVER == "relax"
            else f"直接积分 Landau–Lifshitz–Gilbert 方程 {LLG_TIME_S:.8g} s，alpha 为表中阻尼，进动开启"
        ),
        "relax_torque_threshold": TORQUE_THRESHOLD,
        "source_table": str(TABLE_DEFAULT),
    }


def imaging_record() -> dict:
    return {
        "microscope": {
            "beam_energy_kV": BEAM_KV,
            "defocus_under_um": -DEFOCUS_UM,
            "defocus_over_um": DEFOCUS_UM,
            "spherical_aberration_Cs_mm": CS_MM,
            "chromatic_aberration_Cc_mm": CC_MM,
            "defocus_spread_nm": DEF_SPR_NM,
            "illumination_convergence_mrad": THETA_MRAD,
            "illumination": "coherent",
        },
        "sampling": {
            "pixel_size_nm": CELL_NM,
            "image_size_px": [CANVAS, CANVAS],
            "phase_thickness_nm": THICKNESS_NM,
            "propagator": "PyLorentz.utils.microscopes.Microscope.compute_image",
        },
        "display": {
            "method": "linear",
            "background_gray_level": DISPLAY_BACKGROUND,
            "target_standard_deviation_gray": DISPLAY_STD,
            "output_dtype": "uint8",
        },
        "domain_color": {
            "hue": "(arctan2(-My, Mx) + pi) / (2 pi)",
            "wheel": "clockwise green, yellow, red, pink, purple, blue",
            "saturation": "1 where |m| > 0, else 0",
            "value": "(1 - |Mz|) ** gamma",
            "gamma": (
                f"1，除非样品内 (1-|Mz|) 的中位数落在 ({COLOR_GAMMA_LO}, {COLOR_GAMMA_HI})，"
                f"此时取 log({COLOR_VALUE_TARGET})/log(median)，并限制在 1 到 {COLOR_GAMMA_CAP}"
            ),
            "outside_sample": "black",
        },
        "phase": {
            "magnetic": "Mansuripur, phi = pi * Az / phi0",
            "electrostatic": "sigma(200 kV) * InnerPotential * thickness * support, mean subtracted",
            "total": "phase_B + phase_E",
        },
    }


def parse_mumax_log(log_path: Path) -> dict:
    info = {"mumax_version": None, "gpu": None, "mumax_timestamp": None}
    if not log_path.is_file():
        return info
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("//mumax ") and info["mumax_version"] is None:
            info["mumax_version"] = line[2:].strip()
        elif line.startswith("//GPU info:"):
            info["gpu"] = line.split(":", 1)[1].strip()
        elif line.startswith("//Timestamp:"):
            info["mumax_timestamp"] = line.split(":", 1)[1].strip()
    return info


def parse_torque_table(table_path: Path) -> dict:
    if not table_path.is_file():
        return {"max_torque_T": None, "table_mx": None, "table_my": None, "table_mz": None}
    last = None
    for line in table_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line and not line.startswith("#"):
            last = line
    if last is None:
        return {"max_torque_T": None, "table_mx": None, "table_my": None, "table_mz": None}
    values = [float(part) for part in last.split()]
    return {
        "max_torque_T": values[4] if len(values) > 4 else None,
        "table_mx": values[1] if len(values) > 1 else None,
        "table_my": values[2] if len(values) > 2 else None,
        "table_mz": values[3] if len(values) > 3 else None,
    }


def write_solver_mx3(record: dict, path: Path, seed: int) -> None:
    """relax 走 Mumax relax()。llg 用同样的材料脚本，但改成积分 LLG。"""
    write_mx3(record, path, CELL_NM, NZ, THICKNESS_NM, GRID, seed=seed)
    if SOLVER == "relax":
        return
    text = path.read_text(encoding="ascii")
    old = "RelaxTorqueThreshold = 1e-2\nrelax()\ntableadd(MaxTorque)\n"
    new = f"tableadd(MaxTorque)\nrun({LLG_TIME_S:.8g})\n"
    if old not in text:
        raise RuntimeError(f"无法把 {path} 改成 Landau–Lifshitz–Gilbert 积分")
    path.write_text(text.replace(old, new, 1), encoding="ascii")


def expected_pixels(record: dict) -> int:
    ny, nx = shape_cells(str(record["Shaperation"]))
    return ny * nx


def run_mumax(mumax: Path, mx3: Path, out_dir: Path, port: int, timeout: float) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = CACHE_ROOT / mx3.stem
    if cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "mumax_console.txt"
    command = [
        str(mumax),
        "-f",
        "-gpu",
        "0",
        "-http",
        f"127.0.0.1:{port}",
        "-cache",
        str(cache),
        "-o",
        str(out_dir),
        str(mx3),
    ]
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(
            command,
            cwd=str(mumax.parent),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)
            raise TimeoutError(f"Mumax3 超过 {timeout:.0f} 秒仍未结束：{mx3}")
    if code != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"Mumax3 失败，退出码 {code}\n{tail}")
    ovfs = sorted(out_dir.glob("m*.ovf"))
    if not ovfs:
        raise FileNotFoundError(f"未找到 OVF: {out_dir}")
    return ovfs[-1]


def assess_quality(
    record: dict,
    images: dict | None,
    torque: dict,
    log_info: dict,
    started: str,
    finished: str,
    wall_s: float,
    error: str | None,
) -> dict:
    flags: list[str] = []
    notes: list[str] = []
    if error:
        flags.append("simulation_failed")
    torque_value = torque.get("max_torque_T")
    converged = torque_value is not None and torque_value <= TORQUE_THRESHOLD and not error
    if torque_value is None and not error:
        flags.append("torque_missing")
        converged = False
    elif torque_value is not None and torque_value > TORQUE_THRESHOLD:
        flags.append("torque_above_threshold")
        converged = False

    support_pixels = None
    abs_median = None
    phase_min = None
    phase_max = None
    iou = None
    if images is not None:
        support = images["support"].astype(bool)
        support_pixels = int(support.sum())
        magnitude = np.hypot(np.hypot(images["mx"], images["my"]), images["mz"])
        if support_pixels == 0:
            flags.append("magnetization_absent")
        else:
            abs_median = float(np.median(magnitude[support]))
            if abs_median < 0.9:
                flags.append("magnetization_below_0.9")
        phase = images["phase"]
        if not np.isfinite(phase).all():
            flags.append("nonfinite_phase")
        else:
            phase_min = float(phase.min())
            phase_max = float(phase.max())
        if not np.isfinite(images["mx"]).all():
            flags.append("nonfinite_magnetization")
        expected = expected_pixels(record)
        if support_pixels != expected:
            flags.append("support_pixel_count_mismatch")
            notes.append(f"矩形样品像素 {support_pixels}，几何期望 {expected}")
        iou = mask_iou(images["support"], DATASET_ROOT, str(record["Number"]))
        if iou is not None and iou < IOU_FLAG:
            flags.append("mask_iou_low")

    if converged and not flags:
        status = "converged"
    elif error:
        status = "failed"
    else:
        status = "completed_with_flags"
    return {
        "sample_id": str(record["Number"]),
        "status": status,
        "converged": bool(converged and not flags),
        "anomaly_flags": flags,
        "notes": notes,
        "relax_torque_threshold": TORQUE_THRESHOLD,
        "max_torque_T": torque_value,
        "wall_time_s": round(wall_s, 3),
        "started_at": started,
        "finished_at": finished,
        "mumax_version": log_info.get("mumax_version"),
        "gpu": log_info.get("gpu"),
        "support_pixels": support_pixels,
        "expected_support_pixels": expected_pixels(record),
        "mask_iou_vs_test_data": None if iou is None else round(float(iou), 6),
        "magnetization_abs_median": abs_median,
        "phase_rad_min": phase_min,
        "phase_rad_max": phase_max,
        "error": error,
        "random_seed": magnetic_seed(str(record["Number"])),
    }


def save_arrays(sample_dir: Path, images: dict) -> None:
    mag_dir = sample_dir / "magnetization"
    phase_dir = sample_dir / "phase"
    image_dir = sample_dir / "images"
    for folder in (mag_dir, phase_dir, image_dir):
        folder.mkdir(parents=True, exist_ok=True)
    mx = np.asarray(images["mx"], dtype=np.float32)
    my = np.asarray(images["my"], dtype=np.float32)
    mz = np.asarray(images["mz"], dtype=np.float32)
    np.save(mag_dir / "Mx.npy", mx)
    np.save(mag_dir / "My.npy", my)
    np.save(mag_dir / "Mz.npy", mz)
    np.savez_compressed(
        mag_dir / "plane_magnetization.npz",
        Mx=mx,
        My=my,
        Mz=mz,
        support=images["support"].astype(np.uint8),
    )
    phase = np.asarray(images["phase"], dtype=np.float64)
    np.save(phase_dir / "phase.npy", phase)
    np.savez_compressed(
        phase_dir / "phase_components.npz",
        phase=phase,
        phase_B=np.asarray(images["phase_B"], dtype=np.float64),
        phase_E=np.asarray(images["phase_E"], dtype=np.float64),
        Az=np.asarray(images["Az"], dtype=np.float64),
    )
    save_gray(image_dir / "infocus.png", images["infocus"])
    save_gray(image_dir / "underfocus.png", images["underfocus"])
    save_gray(image_dir / "overfocus.png", images["overfocus"])
    save_rgb(image_dir / "domain.png", images["magnetization"])


def process_sample(record: dict, mumax: Path, timeout: float) -> dict:
    number = str(record["Number"])
    sample_dir = DATA / number
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    sample_dir.mkdir(parents=True)
    write_json(sample_dir / "parameters.json", parameter_record(record))
    write_json(sample_dir / "imaging_parameters.json", imaging_record())
    mx3 = sample_dir / "simulation" / f"{number}.mx3"
    write_solver_mx3(record, mx3, magnetic_seed(number))
    raw_dir = sample_dir / "mumax_raw"
    started = now_iso()
    t0 = datetime.now().timestamp()
    error = None
    images = None
    action = "弛豫" if SOLVER == "relax" else "时间演化"
    print(f"[{number}] {action}开始", flush=True)
    try:
        ovf = run_mumax(mumax, mx3, raw_dir, PORT, timeout)
        dest = sample_dir / "magnetization" / "m000000.ovf"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(ovf), dest)
        mx, my, mz, scale = read_magnetization(dest)
        if not np.isclose(scale, CELL_NM, rtol=0, atol=1e-3):
            raise RuntimeError(f"OVF 像素 {scale} nm，与设定 {CELL_NM} nm 不一致")
        mx, my, mz = crop_to_sample(mx, my, mz)
        mx = pad_to_canvas(mx, CANVAS)
        my = pad_to_canvas(my, CANVAS)
        mz = pad_to_canvas(mz, CANVAS)
        support = np.hypot(np.hypot(mx, my), mz) > 0.5
        images = simulate_images(
            mx,
            my,
            mz,
            support,
            b0_gauss=ms_to_gauss(float(record["Ms"])),
            inner_potential_v=float(record["InnerPotential"]),
            thickness_nm=THICKNESS_NM,
            scale_nm=CELL_NM,
            defocus_nm=DEFOCUS_UM * 1e3,
            beam_v=BEAM_KV * 1e3,
            cs_nm=CS_MM * 1e6,
            cc_nm=CC_MM * 1e6,
            theta_c=THETA_MRAD * 1e-3,
            def_spr_nm=DEF_SPR_NM,
        )
        save_arrays(sample_dir, images)
    except Exception as exc:  # noqa: BLE001 - 单个样品失败时保留质量记录，其余样品继续
        error = f"{type(exc).__name__}: {exc}"
        (sample_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print(f"[{number}] 失败: {error}", flush=True)
    finally:
        cache = CACHE_ROOT / number
        if cache.exists():
            shutil.rmtree(cache, ignore_errors=True)
    finished = now_iso()
    wall_s = datetime.now().timestamp() - t0
    quality = assess_quality(
        record,
        images,
        parse_torque_table(raw_dir / "table.txt"),
        parse_mumax_log(raw_dir / "log.txt"),
        started,
        finished,
        wall_s,
        error,
    )
    write_json(sample_dir / "quality.json", quality)
    print(
        f"[{number}] {quality['status']}，力矩 {quality['max_torque_T']}，用时 {quality['wall_time_s']:.0f} s",
        flush=True,
    )
    return quality


def select_records(table_path: Path, numbers: list[str] | None) -> list[dict]:
    table = load_table(table_path)
    for record in table:
        record["Number"] = str(record["Number"])
    if not numbers:
        chosen = table
    else:
        index = {record["Number"]: record for record in table}
        missing = [number for number in numbers if number not in index]
        if missing:
            raise SystemExit(f"参数表中没有这些编号: {', '.join(missing)}")
        chosen = [index[number] for number in numbers]
    problems = [check_record(record) for record in chosen]
    problems = [item for item in problems if item]
    if problems:
        preview = "\n".join(problems[:8])
        raise SystemExit(f"参数表与编号规则不一致，共 {len(problems)} 行。\n{preview}")
    return chosen


def write_samples_csv(records: list[dict], qualities: dict[str, dict]) -> None:
    rows = []
    for record in records:
        number = str(record["Number"])
        quality = qualities[number]
        rows.append(
            {
                "sample_id": number,
                "Ms_A_per_m": record["Ms"],
                "K_J_per_m3": record["K"],
                "K_vector": record["K_vector"],
                "A_J_per_m": record["A"],
                "DMI_J_per_m2": record["DMI"],
                "Shape": record["Shape"],
                "Shaperation": record["Shaperation"],
                "alpha": record["alpha"],
                "InnerPotential_V": record["InnerPotential"],
                "DMI_type": record["DMI type"],
                "random_seed": magnetic_seed(number),
                "status": quality["status"],
                "converged": quality["converged"],
                "max_torque_T": quality["max_torque_T"],
                "wall_time_s": quality["wall_time_s"],
                "support_pixels": quality["support_pixels"],
                "anomaly_flags": ";".join(quality["anomaly_flags"]),
            }
        )
    METADATA.mkdir(parents=True, exist_ok=True)
    with (METADATA / "samples.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


FINISHED_FILES = (
    "quality.json",
    "images/domain.png",
    "images/infocus.png",
    "images/underfocus.png",
    "images/overfocus.png",
    "magnetization/m000000.ovf",
)


def is_finished(number: str) -> bool:
    """样品目录里过程文件齐全，且质量记录不是失败。"""
    sample_dir = DATA / number
    if not all((sample_dir / name).is_file() for name in FINISHED_FILES):
        return False
    try:
        quality = json.loads((sample_dir / "quality.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return quality.get("sample_id") == number and quality.get("status") in {"converged", "completed_with_flags"}


def pending_records(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """按当前顺序只查一次。已完成的留下，未完成的按原顺序接着生成。"""
    finished = []
    pending = []
    for record in records:
        if is_finished(str(record["Number"])):
            finished.append(record)
        else:
            pending.append(record)
    return finished, pending


def load_saved_quality(number: str) -> dict:
    return json.loads((DATA / number / "quality.json").read_text(encoding="utf-8"))


def write_encoding() -> None:
    payload = {
        "table": str(TABLE_DEFAULT),
        "n_combinations": 6 * 8 * 3 * 3 * 4 * 2,
        "digits": {
            "1_Ms": MS_LEVELS,
            "2_K": K_LEVELS,
            "3_K_vector": KVEC_LEVELS,
            "4_A": A_LEVELS,
            "5_DMI": DMI_LEVELS,
            "6_Shape": SHAPE_LEVELS,
            "7_Shaperation": RATIO_LEVELS,
            "8_alpha": {"1": 1},
            "9_fixed": "1",
            "10_InnerPotential": V0_LEVELS,
            "11_DMI_type": DMITYPE_LEVELS,
        },
    }
    write_json(METADATA / "parameter_encoding.json", payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="按 Benchmark 参数表逐个生成 LTEM 全流程")
    parser.add_argument("--table", type=Path, default=TABLE_DEFAULT)
    parser.add_argument("--numbers", nargs="*", default=None, help="只跑这些编号；省略则跑整张表")
    parser.add_argument("--mumax", type=Path, default=MUMAX_DEFAULT)
    parser.add_argument("--timeout", type=float, default=TIMEOUT_S, help="单个样品的最长秒数")
    return parser


def apply_solver_paths() -> None:
    """按 SOLVER 分开结果目录。relax 与 llg 不会写到同一处。"""
    global DATA, METADATA, CACHE_ROOT, PORT
    DATA = BENCH / SOLVER / "data"
    METADATA = BENCH / SOLVER / "metadata"
    CACHE_ROOT = BENCH / SOLVER / "_cache"
    PORT = 35410 if SOLVER == "relax" else 35420


def main(argv: list[str] | None = None) -> int:
    apply_solver_paths()
    args = build_parser().parse_args(argv)
    mumax_path = Path(args.mumax)
    if not mumax_path.is_file():
        found = shutil.which(str(mumax_path))
        if found:
            args.mumax = Path(found)
        else:
            print(f"找不到 Mumax3: {args.mumax}", file=sys.stderr)
            print("请设置环境变量 MUMAX3_EXE，或把 mumax3 加入 PATH。", file=sys.stderr)
            return 1
    table_path = Path(args.table).expanduser().resolve()
    if not table_path.is_file():
        print(f"找不到参数表: {table_path}", file=sys.stderr)
        return 1
    numbers = [str(item).strip() for item in args.numbers] if args.numbers else None
    records = select_records(table_path, numbers)
    DATA.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    write_encoding()
    finished, pending = pending_records(records)
    print(f"参数表：{table_path}", flush=True)
    if finished:
        print(f"已完成 {len(finished)} 个。", flush=True)
    if not pending:
        print("没有需要继续的编号。", flush=True)
        return 0
    print(
        f"从 {pending[0]['Number']} 继续，待生成 {len(pending)} 个，一次一个，输出 {DATA}",
        flush=True,
    )
    batch_started = datetime.now().timestamp()
    qualities = {str(record["Number"]): load_saved_quality(str(record["Number"])) for record in finished}
    for record in pending:
        quality = process_sample(record, args.mumax, args.timeout)
        qualities[quality["sample_id"]] = quality
    write_samples_csv(records, qualities)
    new_ids = {str(record["Number"]) for record in pending}
    sample_times = [float(qualities[number]["wall_time_s"]) for number in new_ids]
    total_s = float(sum(sample_times))
    mean_s = total_s / len(sample_times)
    batch_s = datetime.now().timestamp() - batch_started
    write_json(
        METADATA / "timing.json",
        {
            "n_samples": len(pending),
            "n_already_finished": len(finished),
            "solver": SOLVER,
            "timeout_s": args.timeout,
            "total_sample_wall_time_s": total_s,
            "mean_sample_wall_time_s": mean_s,
            "batch_wall_time_s": batch_s,
            "unit": "seconds",
            "note": "一次只运行一个样品。total 是本批新生成样品的秒表之和。",
        },
    )
    failed = [number for number in new_ids if qualities[number]["status"] == "failed"]
    converged = sum(1 for number in new_ids if qualities[number]["converged"])
    print(
        f"全部结束。本批收敛 {converged} / {len(pending)}，失败 {len(failed)}。"
        f"墙钟 {batch_s:.1f} s，样品秒表平均 {mean_s:.1f} s。",
        flush=True,
    )
    if failed:
        print("失败样品: " + ", ".join(failed), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
