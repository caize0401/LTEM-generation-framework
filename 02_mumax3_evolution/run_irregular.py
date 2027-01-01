# -*- coding: utf-8 -*-
"""不规则掩膜的 LTEM 全流程。

参数表每 8 行共用两个掩膜，每行各出两个结果，共 48 组。
成像和色轮与 mumax3_detailed_process_2 相同。随机种子同样忽略内电势。
同一掩膜、同一磁参数只弛豫一次，四个内电势共用磁矩，再分别算相位和离焦。
弛豫按小组并行，每组占用一块 GPU 上的独立端口。
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from PIL import Image

MUMX_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MUMX_DIR))

from generate_ltem import (  # noqa: E402
    MUMAX_DEFAULT,
    ms_to_gauss,
    parse_vector,
    read_magnetization,
    save_gray,
    save_rgb,
    simulate_images,
)

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DATA = REPO / "outputs" / "irregular" / "data"
METADATA = REPO / "outputs" / "irregular" / "metadata"
MASK_DIR = REPO / "01_preprocessing" / "geometry" / "masks"
TABLE_PATH = REPO / "01_preprocessing" / "geometry" / "factor_mask.xlsx"
PREPARED_DIR = REPO / "01_preprocessing" / "geometry" / "masks_mumax"
MUMAX_EXE = MUMAX_DEFAULT

SOURCE_GRID = 512
GRID = 256
CELL_NM = 2.0
NZ = 1
THICKNESS_NM = 10.0
BEAM_KV = 200.0
DEFOCUS_UM = 100.0
CS_MM = 1.0
CC_MM = 5.0
THETA_MRAD = 0.0
DEF_SPR_NM = 120.0
TORQUE_THRESHOLD = 1e-2
TIMEOUT_S = 1800.0
WORKERS = 3
MASK_IDS = [f"{i:06d}" for i in range(1, 7)]


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def magnetic_seed(number: str) -> int:
    """第 10 位内电势固定为 1，只改内电势时初态不变。"""
    text = str(number).strip()
    base = text[:9] + "1" + text[10:]
    return int(base) % (2**31 - 1) or 1


def load_records(path: Path) -> list[dict]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.active
    rows = list(sheet.iter_rows(values_only=True))
    workbook.close()
    header = [str(item) for item in rows[0]]
    records = []
    for row in rows[1:]:
        if row[0] is None:
            continue
        item = {name: value for name, value in zip(header, row)}
        number = str(item["Number"]).strip()
        if number.endswith(".0"):
            number = number[:-2]
        item["Number"] = number
        records.append(item)
    return records


def masks_for_row(index: int) -> list[str]:
    pair = index // 8
    return [MASK_IDS[pair * 2], MASK_IDS[pair * 2 + 1]]


def downsample_mask(array: np.ndarray) -> np.ndarray:
    """512×512 二值掩膜按 2×2 小块缩到 256×256。小块里至少一半是材料才保留。"""
    if array.shape != (SOURCE_GRID, SOURCE_GRID):
        raise ValueError(f"掩膜尺寸 {array.shape}，需要 {(SOURCE_GRID, SOURCE_GRID)}")
    binary = array > 0
    factor = SOURCE_GRID // GRID
    block = binary.reshape(GRID, factor, GRID, factor)
    return block.mean(axis=(1, 3)) >= 0.5


def load_mask(mask_id: str) -> np.ndarray:
    array = np.load(MASK_DIR / f"{mask_id}_mask.npy")
    scaled = downsample_mask(array)
    scaled_dir = ROOT / "datasets" / "masks_256"
    scaled_dir.mkdir(parents=True, exist_ok=True)
    np.save(scaled_dir / f"{mask_id}_mask.npy", scaled.astype(np.uint8))
    Image.fromarray(np.where(scaled, np.uint8(255), np.uint8(0)), mode="L").save(
        scaled_dir / f"{mask_id}_mask.png"
    )
    return scaled


def prepare_mumax_png(mask_id: str, mask: np.ndarray) -> Path:
    """Mumax 把黑色当样品，读入时还会上下翻转。这里预先反过来。"""
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    image = np.where(np.flipud(mask), np.uint8(0), np.uint8(255))
    path = PREPARED_DIR / f"{mask_id}.png"
    Image.fromarray(image, mode="L").save(path)
    return path


def write_mx3(path: Path, record: dict, seed: int, mask_png: Path, relax: bool) -> None:
    ux, uy, uz = parse_vector(record["K_vector"])
    dmi = float(record["DMI"])
    if str(record["DMI type"]).strip().lower() == "bulk":
        dmi_line = f"Dbulk = {dmi:.8g}\nDind = 0"
    else:
        dmi_line = f"Dind = {dmi:.8g}\nDbulk = 0"
    png = mask_png.resolve().as_posix()
    tail = "relax()\ntableadd(MaxTorque)\ntablesave()\nsave(m)\n" if relax else "save(m)\n"
    script = f"""// LTEM {record['Number']} mask {record.get('mask_id', '')}
SetGridsize({GRID}, {GRID}, {NZ})
SetCellsize({CELL_NM * 1e-9:.8g}, {CELL_NM * 1e-9:.8g}, {CELL_NM * 1e-9:.8g})
Msat = {float(record['Ms']):.8g}
Aex = {float(record['A']):.8g}
Ku1 = {float(record['K']):.8g}
AnisU = vector({ux:.8g}, {uy:.8g}, {uz:.8g})
alpha = {float(record['alpha']):.8g}
{dmi_line}
SetGeom(imageShape("{png}"))
m = RandomMagSeed({seed})
RelaxTorqueThreshold = {TORQUE_THRESHOLD:.8g}
{tail}"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="ascii")


def run_mumax(mx3: Path, out_dir: Path, port: int, timeout: float) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "_kernel_cache"
    cache.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "mumax_console.txt"
    command = [
        str(MUMAX_EXE),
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
            cwd=str(MUMAX_EXE.parent),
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


def parse_log(log_path: Path) -> dict:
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


def parse_torque(table_path: Path) -> float | None:
    if not table_path.is_file():
        return None
    last = None
    for line in table_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line and not line.startswith("#"):
            last = line
    if last is None:
        return None
    parts = last.split()
    return float(parts[4]) if len(parts) > 4 else None


def check_geometry(mask_id: str, mask: np.ndarray, png: Path) -> None:
    """不弛豫，只核对 Mumax 几何和掩膜是否逐像素重合。"""
    work = ROOT / "_geometry_check"
    if work.exists():
        shutil.rmtree(work)
    record = {
        "Number": "geometry",
        "mask_id": mask_id,
        "Ms": 34000,
        "K": -1e5,
        "K_vector": "(0, 0, 1)",
        "A": 5e-12,
        "DMI": 0,
        "alpha": 1,
        "DMI type": "Bulk",
    }
    mx3 = work / "check.mx3"
    write_mx3(mx3, record, seed=1, mask_png=png, relax=False)
    ovf = run_mumax(mx3, work / "out", port=35380, timeout=180)
    mx, my, mz, _scale = read_magnetization(ovf)
    got = np.hypot(np.hypot(mx, my), mz) > 0.5
    if not np.array_equal(got, mask):
        raise SystemExit(f"掩膜 {mask_id} 与 Mumax 几何不一致，停止后续计算")
    shutil.rmtree(work)
    print(f"掩膜 {mask_id} 与 Mumax 几何逐像素一致", flush=True)


def save_sample(
    sample_dir: Path,
    record: dict,
    mask: np.ndarray,
    mask_png: Path,
    seed: int,
    mx: np.ndarray,
    my: np.ndarray,
    mz: np.ndarray,
    ovf: Path,
    raw_dir: Path,
    relax_s: float,
) -> dict:
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    sample_dir.mkdir(parents=True)
    support = mask
    mx = np.where(support, mx, 0.0)
    my = np.where(support, my, 0.0)
    mz = np.where(support, mz, 0.0)
    t0 = datetime.now().timestamp()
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
    mag_dir = sample_dir / "magnetization"
    phase_dir = sample_dir / "phase"
    image_dir = sample_dir / "images"
    mag_dir.mkdir(parents=True, exist_ok=True)
    np.save(mag_dir / "Mx.npy", np.asarray(images["mx"], dtype=np.float32))
    np.save(mag_dir / "My.npy", np.asarray(images["my"], dtype=np.float32))
    np.save(mag_dir / "Mz.npy", np.asarray(images["mz"], dtype=np.float32))
    np.savez_compressed(
        mag_dir / "plane_magnetization.npz",
        Mx=images["mx"].astype(np.float32),
        My=images["my"].astype(np.float32),
        Mz=images["mz"].astype(np.float32),
        support=support.astype(np.uint8),
    )
    shutil.copyfile(ovf, mag_dir / "m000000.ovf")
    phase_dir.mkdir(parents=True, exist_ok=True)
    np.save(phase_dir / "phase.npy", np.asarray(images["phase"], dtype=np.float64))
    np.savez_compressed(
        phase_dir / "phase_components.npz",
        phase=images["phase"].astype(np.float64),
        phase_B=images["phase_B"].astype(np.float64),
        phase_E=images["phase_E"].astype(np.float64),
        Az=images["Az"].astype(np.float64),
    )
    image_dir.mkdir(parents=True, exist_ok=True)
    save_gray(image_dir / "infocus.png", images["infocus"])
    save_gray(image_dir / "underfocus.png", images["underfocus"])
    save_gray(image_dir / "overfocus.png", images["overfocus"])
    save_rgb(image_dir / "domain.png", images["magnetization"])
    sim = sample_dir / "simulation"
    write_mx3(sim / f"{sample_dir.name}.mx3", {**record, "mask_id": record["mask_id"]}, seed, mask_png, relax=True)
    dest_raw = sample_dir / "mumax_raw"
    if dest_raw.exists():
        shutil.rmtree(dest_raw)
    shutil.copytree(raw_dir, dest_raw, ignore=shutil.ignore_patterns("_kernel_cache"))
    imaging_s = datetime.now().timestamp() - t0
    torque = parse_torque(dest_raw / "table.txt")
    log_info = parse_log(dest_raw / "log.txt")
    flags = []
    if torque is None:
        flags.append("torque_missing")
    elif torque > TORQUE_THRESHOLD:
        flags.append("torque_above_threshold")
    got = np.hypot(np.hypot(mx, my), mz) > 0.5
    overlap = float((got & support).sum())
    union = float((got | support).sum())
    iou = overlap / union if union else 0.0
    if iou < 0.99:
        flags.append("mask_mismatch")
    infocus_ok = np.array_equal(np.array(Image.open(image_dir / "infocus.png")), np.where(support, 255, 0).astype(np.uint8))
    if not infocus_ok:
        flags.append("infocus_not_mask")
    converged = torque is not None and torque <= TORQUE_THRESHOLD and not flags
    quality = {
        "sample_id": sample_dir.name,
        "parameter_number": record["Number"],
        "mask_id": record["mask_id"],
        "status": "converged" if converged else "completed_with_flags",
        "converged": converged,
        "max_torque_T": torque,
        "relax_time_s": relax_s,
        "imaging_time_s": imaging_s,
        "wall_time_s": relax_s + imaging_s,
        "mask_iou": iou,
        "support_pixels": int(support.sum()),
        "anomaly_flags": flags,
        "mumax_version": log_info["mumax_version"],
        "gpu": log_info["gpu"],
        "finished": now_iso(),
    }
    parameters = {
        "sample_id": sample_dir.name,
        "parameter_number": record["Number"],
        "random_seed": seed,
        "random_seed_note": "编号第 10 位内电势固定为 1 后再取模，只改 InnerPotential 时初态相同",
        "mask_id": record["mask_id"],
        "mask_file": f"datasets/masks/{record['mask_id']}_mask.npy",
        "grid": [GRID, GRID, NZ],
        "cell_size_nm": CELL_NM,
        "phase_thickness_nm": THICKNESS_NM,
        "parameters": [
            {"name": "Ms", "value": float(record["Ms"]), "unit": "A/m"},
            {"name": "K", "value": float(record["K"]), "unit": "J/m^3"},
            {"name": "K_vector", "value": str(record["K_vector"]), "unit": "1"},
            {"name": "A", "value": float(record["A"]), "unit": "J/m"},
            {"name": "DMI", "value": float(record["DMI"]), "unit": "J/m^2"},
            {"name": "alpha", "value": float(record["alpha"]), "unit": "1"},
            {"name": "InnerPotential", "value": float(record["InnerPotential"]), "unit": "V"},
            {"name": "DMI type", "value": str(record["DMI type"]), "unit": "1"},
            {"name": "Mask", "value": record["mask_id"], "unit": "1"},
        ],
    }
    imaging = {
        "beam_energy_kV": BEAM_KV,
        "defocus_under_um": -DEFOCUS_UM,
        "defocus_over_um": DEFOCUS_UM,
        "spherical_aberration_Cs_mm": CS_MM,
        "chromatic_aberration_Cc_mm": CC_MM,
        "defocus_spread_nm": DEF_SPR_NM,
        "illumination_convergence_mrad": THETA_MRAD,
        "pixel_size_nm": CELL_NM,
        "image_size_px": [GRID, GRID],
        "infocus": "掩膜本身，白色为材料",
        "domain_hue": "(arctan2(-My, Mx) + pi) / (2 pi)",
    }
    write_json(sample_dir / "parameters.json", parameters)
    write_json(sample_dir / "imaging_parameters.json", imaging)
    write_json(sample_dir / "quality.json", quality)
    return quality


def relax_group(group: dict) -> list[dict]:
    mask = load_mask(group["mask_id"])
    png = prepare_mumax_png(group["mask_id"], mask)
    work = ROOT / "_relax" / f"{group['seed']}_{group['mask_id']}"
    if work.exists():
        shutil.rmtree(work)
    representative = dict(group["records"][0])
    representative["mask_id"] = group["mask_id"]
    mx3 = work / "relax.mx3"
    write_mx3(mx3, representative, group["seed"], png, relax=True)
    print(
        f"[弛豫] 种子 {group['seed']} 掩膜 {group['mask_id']}，"
        f"{len(group['records'])} 个内电势共用，端口 {group['port']}",
        flush=True,
    )
    t0 = datetime.now().timestamp()
    ovf = run_mumax(mx3, work / "raw", group["port"], TIMEOUT_S)
    relax_s = datetime.now().timestamp() - t0
    mx, my, mz, scale = read_magnetization(ovf)
    if not np.isclose(scale, CELL_NM, rtol=0, atol=1e-3):
        raise RuntimeError(f"像素 {scale} nm，与设定 {CELL_NM} nm 不一致")
    qualities = []
    for record in group["records"]:
        sample_id = f"{record['Number']}_{group['mask_id']}"
        stamped = dict(record)
        stamped["mask_id"] = group["mask_id"]
        quality = save_sample(
            DATA / sample_id,
            stamped,
            mask,
            png,
            group["seed"],
            mx,
            my,
            mz,
            ovf,
            work / "raw",
            relax_s,
        )
        qualities.append(quality)
        print(
            f"[{sample_id}] {quality['status']}，力矩 {quality['max_torque_T']}，"
            f"弛豫 {relax_s:.0f} s，出图 {quality['imaging_time_s']:.1f} s",
            flush=True,
        )
    return qualities


def build_groups(records: list[dict]) -> list[dict]:
    grouped: dict[tuple[int, str], dict] = {}
    order: list[tuple[int, str]] = []
    for index, record in enumerate(records):
        for mask_id in masks_for_row(index):
            seed = magnetic_seed(record["Number"])
            key = (seed, mask_id)
            if key not in grouped:
                grouped[key] = {"seed": seed, "mask_id": mask_id, "records": [], "port": 0}
                order.append(key)
            grouped[key]["records"].append(record)
    groups = [grouped[key] for key in order]
    for index, group in enumerate(groups):
        group["port"] = 35410 + index
    return groups


def write_metadata(records: list[dict], qualities: list[dict], batch_s: float, workers: int) -> None:
    METADATA.mkdir(parents=True, exist_ok=True)
    by_id = {item["sample_id"]: item for item in qualities}
    rows = []
    for index, record in enumerate(records):
        for mask_id in masks_for_row(index):
            sample_id = f"{record['Number']}_{mask_id}"
            quality = by_id[sample_id]
            rows.append(
                {
                    "sample_id": sample_id,
                    "parameter_number": record["Number"],
                    "mask_id": mask_id,
                    "Ms_A_per_m": float(record["Ms"]),
                    "K_J_per_m3": float(record["K"]),
                    "K_vector": str(record["K_vector"]),
                    "A_J_per_m": float(record["A"]),
                    "DMI_J_per_m2": float(record["DMI"]),
                    "alpha": float(record["alpha"]),
                    "InnerPotential_V": float(record["InnerPotential"]),
                    "DMI_type": str(record["DMI type"]),
                    "random_seed": magnetic_seed(record["Number"]),
                    "status": quality["status"],
                    "converged": quality["converged"],
                    "max_torque_T": quality["max_torque_T"],
                    "relax_time_s": quality["relax_time_s"],
                    "imaging_time_s": quality["imaging_time_s"],
                    "mask_iou": quality["mask_iou"],
                    "support_pixels": quality["support_pixels"],
                }
            )
    with (METADATA / "samples.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    relax_times = {}
    for item in qualities:
        relax_times[(item["random_seed"] if "random_seed" in item else None, item["mask_id"])] = item["relax_time_s"]
    unique_relax = {}
    for row in rows:
        unique_relax[(row["random_seed"], row["mask_id"])] = row["relax_time_s"]
    relax_sum = float(sum(unique_relax.values()))
    timing = {
        "n_results": len(rows),
        "n_relaxations": len(unique_relax),
        "workers": workers,
        "batch_wall_time_s": batch_s,
        "mean_result_wall_time_s": batch_s / len(rows),
        "total_relax_time_s": relax_sum,
        "mean_relax_time_s": relax_sum / len(unique_relax),
        "unit": "seconds",
        "note": "同一掩膜和磁参数只弛豫一次。batch_wall_time_s 是并行之后的墙钟时间。mean_result_wall_time_s = 墙钟 / 48。",
    }
    write_json(METADATA / "timing.json", timing)
    readme = f"""不规则掩膜 LTEM 模拟（{len(rows)} 组）

参数表 datasets/factor_mask.xlsx 有 24 行，没有 Shape 和 Shaperation。
每 8 行对应两个掩膜：1–8 行用 000001 和 000002，9–16 行用 000003 和 000004，
17–24 行用 000005 和 000006。每行各生成两个结果，样品目录为 编号_掩膜号。

原始掩膜是 512×512，白色为材料。计算网格是 256×256，所以先按 2×2 小块缩小：
小块里至少一半像素是材料，缩小后的像素才算材料。缩小结果在 datasets/masks_256，
正焦图与它相同。
Mumax 的 imageShape 把黑色当成样品，读图时还会把上下颠倒。
因此 datasets/masks_mumax 里的图是缩小掩膜上下翻转、黑白对调之后的版本。
网格 256×256×1，格子 2 nm，不再做矩形那种半格平移和裁剪补零。
相位厚度 10 nm。成像 200 kV，离焦 ±100 μm，相干照明。
随机种子忽略编号第 10 位内电势。磁畴色相 (atan2(-My, Mx)+π)/(2π)。

弛豫 {len(unique_relax)} 次，{workers} 路并行。
墙钟 {batch_s:.1f} s，平均每个结果 {batch_s / len(rows):.1f} s。
弛豫时间合计 {relax_sum:.1f} s，平均每次弛豫 {relax_sum / len(unique_relax):.1f} s。
"""
    (ROOT / "README.txt").write_text(readme, encoding="utf-8")
    print(
        f"全流程墙钟 {batch_s:.1f} s，平均每个结果 {batch_s / len(rows):.1f} s，"
        f"弛豫 {len(unique_relax)} 次、平均 {relax_sum / len(unique_relax):.1f} s。",
        flush=True,
    )


def main() -> int:
    global MUMAX_EXE
    parser = argparse.ArgumentParser(description="不规则掩膜 LTEM 全流程")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--mumax", type=Path, default=MUMAX_EXE)
    args = parser.parse_args()
    MUMAX_EXE = Path(args.mumax)
    if not MUMAX_EXE.is_file():
        found = shutil.which(str(MUMAX_EXE))
        if found:
            MUMAX_EXE = Path(found)
        else:
            print(f"找不到 Mumax3: {MUMAX_EXE}", file=sys.stderr)
            print("请设置环境变量 MUMAX3_EXE，或把 mumax3 加入 PATH。", file=sys.stderr)
            return 1
    if not MUMAX_EXE.is_file():
        print(f"找不到 Mumax3: {MUMAX_EXE}", file=sys.stderr)
        return 1
    records = load_records(TABLE_PATH)
    if len(records) != 24:
        print(f"参数表应有 24 行，实际 {len(records)}", file=sys.stderr)
        return 1
    masks = {mask_id: load_mask(mask_id) for mask_id in MASK_IDS}
    pngs = {mask_id: prepare_mumax_png(mask_id, masks[mask_id]) for mask_id in MASK_IDS}
    check_geometry("000001", masks["000001"], pngs["000001"])
    groups = build_groups(records)
    print(f"结果 48 组，弛豫 {len(groups)} 次，并行 {args.workers} 路", flush=True)
    started = datetime.now().timestamp()
    qualities: list[dict] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(relax_group, group): group for group in groups}
        for future in as_completed(futures):
            group = futures[future]
            try:
                qualities.extend(future.result())
            except Exception as exc:  # noqa: BLE001
                message = f"种子 {group['seed']} 掩膜 {group['mask_id']}: {exc}"
                errors.append(message)
                print(message, flush=True)
                traceback.print_exc()
    batch_s = datetime.now().timestamp() - started
    if errors or len(qualities) != 48:
        print(f"未完成。成功 {len(qualities)}，失败 {len(errors)}。", flush=True)
        for message in errors:
            print(message, flush=True)
        return 1
    write_metadata(records, qualities, batch_s, args.workers)
    relax_root = ROOT / "_relax"
    if relax_root.exists():
        shutil.rmtree(relax_root)
    failed = [item["sample_id"] for item in qualities if not item["converged"]]
    print(f"全部结束。收敛 {sum(item['converged'] for item in qualities)} / {len(qualities)}。", flush=True)
    if failed:
        print("未收敛: " + ", ".join(failed), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
