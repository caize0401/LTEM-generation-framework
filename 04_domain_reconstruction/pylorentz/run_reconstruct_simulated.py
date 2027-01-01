# -*- coding: utf-8 -*-
"""用详细流程里的正焦、过焦、欠焦重建磁畴，并与同组 domain.png 比较。

输出目录结构和 F:\\program\\LTEM\\LTEM generation framework\\04_domain_reconstruction\\pylorentz\\results 的 domains、metrics 一致。
成像条件与生成这些图时相同：200 kV，离焦 ±100 μm，像素 2 nm，球差 1 mm。

色轮和测试集不是同一个零点。本目录的磁畴图是顺时针绿黄红粉紫蓝，
色相 (atan2(-My, Mx)+π)/(2π)。这套模拟里 atan2(By, Bx) 对齐 atan2(My, Mx)，
所以重建用镜像后再转 180°。测试集 results/domains 仍是镜像加 90.02°。
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import openpyxl

DATA_ROOT = Path(__file__).resolve().parents[2] / "outputs" / "mumax3_evolution" / "relax" / "data"
OUT_ROOT = Path(__file__).resolve().parent / "results_simulated"
PY_SCRIPT = Path(__file__).resolve().parent / "reconstruct_domains.py"
PYTHON = Path(sys.executable)

ROLES = {
    "infocus": "infocus.png",
    "overfocus": "overfocus.png",
    "underfocus": "underfocus.png",
    "magnetization": "domain.png",
}

# 与 generate_ltem.color_magnetization 同一套：镜像后转 180°。
# 不要改成测试集的 90.02°，那个零点对不上这套磁矩色相。
OURS_MIRROR = True
OURS_OFFSET_RAD = math.pi
# 亮度也对齐 color_magnetization，不沿用测试集的 induction_brightness。
# 93 分位当作完全面内；先轻度锐化，把 TIE 抹宽的畴壁收回去。
# 局部衬度低于这个值时是均匀面内畴，整块保持满亮度。
BRIGHT_CONTRAST_FLOOR = 0.12
BRIGHT_FULL_PERCENTILE = 93.0
BRIGHT_SHARP_SIGMA = 1.0
BRIGHT_SHARP_AMOUNT = 0.6
MUMX_DIR = Path(__file__).resolve().parents[2] / "02_mumax3_evolution"


def parameter_map(sample_dir: Path) -> dict:
    payload = json.loads((sample_dir / "parameters.json").read_text(encoding="utf-8"))
    return {item["name"]: item["value"] for item in payload["parameters"]}


def stage_inputs() -> tuple[Path, Path, list[str]]:
    input_dir = OUT_ROOT / "input"
    if input_dir.exists():
        shutil.rmtree(input_dir)
    for role in ROLES:
        (input_dir / role).mkdir(parents=True)

    stems = []
    rows = []
    for sample_dir in sorted(p for p in DATA_ROOT.iterdir() if p.is_dir()):
        images = sample_dir / "images"
        needed = [images / name for name in ROLES.values()]
        if not all(path.is_file() for path in needed):
            print(f"跳过 {sample_dir.name}：缺正焦、过焦、欠焦或磁畴")
            continue
        stem = sample_dir.name
        for role, filename in ROLES.items():
            shutil.copyfile(images / filename, input_dir / role / f"{stem}.png")
        params = parameter_map(sample_dir)
        rows.append(
            [
                stem,
                params.get("InnerPotential"),
                params.get("Shape"),
                params.get("Shaperation"),
                params.get("DMI"),
                params.get("DMI type"),
            ]
        )
        stems.append(stem)

    table_path = OUT_ROOT / "factor_table.xlsx"
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["Number", "InnerPotential", "Shape", "Shaperation", "DMI", "DMI type"])
    for row in rows:
        sheet.append(row)
    workbook.save(table_path)
    workbook.close()
    return input_dir, table_path, stems


def main() -> int:
    input_dir, table_path, stems = stage_inputs()
    if not stems:
        print("没有可重建的样品", file=sys.stderr)
        return 1
    save_dir = OUT_ROOT / "domains"
    metrics_dir = OUT_ROOT / "metrics"
    print(f"样品 {len(stems)} 组：{', '.join(stems)}")
    command = [
        str(PYTHON),
        str(PY_SCRIPT),
        "--data-dir",
        str(input_dir),
        "--save-dir",
        str(save_dir),
        "--metrics-dir",
        str(metrics_dir),
        "--factor-table",
        str(table_path),
        "--defocus-nm",
        "1e5",
        "--scale",
        "2",
        "--beam-kv",
        "200",
        "--cs-mm",
        "1",
        "--qc",
        "0",
    ]
    completed = subprocess.run(command, cwd=str(PY_SCRIPT.parent), check=False)
    if completed.returncode != 0:
        return int(completed.returncode)
    return recolor_existing()


def load_reconstruct():
    sys.path.insert(0, str(PY_SCRIPT.parent))
    import reconstruct_domains as rd

    return rd


def colorwheel_record() -> dict:
    return {
        "wheel": "clockwise green, yellow, red, pink, purple, blue",
        "mirror": OURS_MIRROR,
        "offset_rad": OURS_OFFSET_RAD,
        "offset_deg": 180.0,
        "hue": "(arctan2(-My, Mx) + pi) / (2 pi)",
        "reference": "02_mumax3_evolution/generate_ltem.py color_magnetization",
        "note": (
            "与测试集同为顺时针绿黄红粉紫蓝。本流程 atan2(By, Bx) 对齐 atan2(My, Mx)，"
            "镜像后旋转 180°。亮度按 color_magnetization 的 1-|Mz| 曲线，从感应强度估计，"
            "不用测试集的 induction_brightness。测试集 results/domains 仍是 90.02456841245849°，不要混用。"
        ),
    }


def domain_brightness(magnitude, mask):
    """用和磁畴真值相同的亮度曲线，避免重建线条铺满畴壁两侧。"""
    import numpy as np
    import scipy.ndimage as ndi

    if str(MUMX_DIR) not in sys.path:
        sys.path.insert(0, str(MUMX_DIR))
    from generate_ltem import COLOR_GAMMA_CAP, COLOR_GAMMA_HI, COLOR_GAMMA_LO, COLOR_VALUE_TARGET

    field = np.asarray(magnitude, dtype=np.float64)
    inside = np.asarray(mask, dtype=bool) & np.isfinite(field) & (field > 0)
    value = np.zeros(field.shape, dtype=np.float64)
    if not np.any(inside):
        return value
    local_mean = ndi.uniform_filter(field, size=9)
    local_sq = ndi.uniform_filter(field**2, size=9)
    local_contrast = np.sqrt(np.clip(local_sq - local_mean**2, 0.0, None)) / (local_mean + 1e-6)
    if float(np.median(local_contrast[inside])) < BRIGHT_CONTRAST_FLOOR:
        value[inside] = 1.0
        return value
    sharp = field
    if BRIGHT_SHARP_SIGMA > 0 and BRIGHT_SHARP_AMOUNT > 0:
        blur = ndi.gaussian_filter(field, BRIGHT_SHARP_SIGMA)
        sharp = np.clip(field + BRIGHT_SHARP_AMOUNT * (field - blur), 0.0, None)
    ref = float(np.percentile(sharp[inside], BRIGHT_FULL_PERCENTILE))
    if ref <= 0:
        value[inside] = 1.0
        return value
    in_plane = np.clip(sharp / ref, 0.0, 1.0)
    base = 1.0 - np.sqrt(np.clip(1.0 - in_plane**2, 0.0, 1.0))
    median = float(np.median(base[inside]))
    gamma = 1.0
    if COLOR_GAMMA_LO < median < COLOR_GAMMA_HI:
        gamma = float(np.log(COLOR_VALUE_TARGET) / np.log(median))
        gamma = float(np.clip(gamma, 1.0, COLOR_GAMMA_CAP))
    value[inside] = base[inside] ** gamma
    return value


def render_ours(rd, bx, by, hard):
    import numpy as np
    from matplotlib import colors

    angle = rd.prediction_angle(bx, by, OURS_MIRROR, OURS_OFFSET_RAD)
    hue = np.mod(angle, 2.0 * np.pi) / (2.0 * np.pi)
    value = domain_brightness(np.hypot(bx, by), hard)
    saturation = np.ones(hue.shape, dtype=np.float64)
    rgb = colors.hsv_to_rgb(np.stack([hue, saturation, value], axis=-1))
    rgb[~hard] = 0.0
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def direction_ours(rd, bx, by, gt_hsv, hard) -> dict:
    import numpy as np
    from PyLorentz.utils import metrics as pl_metrics

    weight = hard & (gt_hsv[..., 1] > 0.3) & (gt_hsv[..., 2] > 0.2) & np.isfinite(bx) & np.isfinite(by)
    empty = {
        "angle_mae_deg": float("nan"),
        "direction_accuracy": float("nan"),
        "acc_Bx": float("nan"),
        "acc_By": float("nan"),
        "fg_pixels": int(np.count_nonzero(weight)),
    }
    if np.count_nonzero(weight) < 10:
        return empty
    gt_angle = gt_hsv[..., 0] * (2.0 * np.pi)
    pred_angle = rd.prediction_angle(bx, by, OURS_MIRROR, OURS_OFFSET_RAD)
    delta = np.angle(np.exp(1j * (gt_angle - pred_angle)))
    gt_x = np.cos(gt_angle)
    gt_y = np.sin(gt_angle)
    pred_x = np.cos(pred_angle)
    pred_y = np.sin(pred_angle)
    empty.update(
        {
            "angle_mae_deg": float(np.degrees(np.mean(np.abs(delta[weight])))),
            "direction_accuracy": float(np.mean(np.cos(delta[weight]))),
            "acc_Bx": float(pl_metrics.accuracy(gt_x[weight], pred_x[weight])),
            "acc_By": float(pl_metrics.accuracy(gt_y[weight], pred_y[weight])),
        }
    )
    return empty


def append_reconstructions(stems: list[str]) -> int:
    """只重建指定样品，使用 results/domains 的固定色轮，并补进 domains 和 metrics。"""
    import numpy as np
    from PIL import Image

    rd = load_reconstruct()
    summary_path = OUT_ROOT / "metrics" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    input_dir = OUT_ROOT / "input"
    save_dir = OUT_ROOT / "domains"
    metrics_dir = OUT_ROOT / "metrics"
    induction_dir = save_dir / "induction"
    for role in ROLES:
        (input_dir / role).mkdir(parents=True, exist_ok=True)
    induction_dir.mkdir(parents=True, exist_ok=True)

    table_rows = []
    new_rows = []
    beam_v = 200.0 * 1000.0
    for stem in stems:
        sample_dir = DATA_ROOT / stem
        images = sample_dir / "images"
        for role, filename in ROLES.items():
            shutil.copyfile(images / filename, input_dir / role / f"{stem}.png")
        params = parameter_map(sample_dir)
        table_rows.append(
            [
                stem,
                params.get("InnerPotential"),
                params.get("Shape"),
                params.get("Shaperation"),
                params.get("DMI"),
                params.get("DMI type"),
            ]
        )
        under = rd.load_gray(input_dir / "underfocus" / f"{stem}.png")
        infocus = rd.load_gray(input_dir / "infocus" / f"{stem}.png")
        over = rd.load_gray(input_dir / "overfocus" / f"{stem}.png")
        hard, soft = rd.specimen_masks(infocus)
        under_use, over_use = rd.linearize_defocus_pair(
            under, over, scale=2.0, defocus_nm=1.0e5, beam_v=beam_v, cs_nm=1.0e6
        )
        bx, by, phase = rd.reconstruct_one(
            under_use, infocus, over_use, soft, scale=2.0, defocus_nm=1.0e5, beam_v=beam_v, qc=0.0, sym=True
        )
        pred = render_ours(rd, bx, by, hard)
        Image.fromarray(pred, mode="RGB").save(save_dir / f"{stem}.png")
        np.savez_compressed(
            induction_dir / f"{stem}.npz",
            Bx=bx.astype(np.float32),
            By=by.astype(np.float32),
            phase_B=phase.astype(np.float32),
            mask=hard.astype(np.uint8),
        )
        gt = rd.load_rgb(input_dir / "magnetization" / f"{stem}.png")
        from matplotlib import colors

        gt_hsv = colors.rgb_to_hsv(gt.astype(np.float64) / 255.0)
        comparison = metrics_dir / "comparisons" / f"{stem}.png"
        temporary = comparison.with_suffix(".tmp.png")
        rd.save_comparison(temporary, under, infocus, over, pred, gt)
        temporary.replace(comparison)
        row = {
            "filename": stem,
            "focus_corr": rd.focus_correlation(over, under),
            "InnerPotential": float(params.get("InnerPotential")),
            "Shape": params.get("Shape"),
            "Shaperation": params.get("Shaperation"),
            "DMI": params.get("DMI"),
            "DMI_type": params.get("DMI type"),
        }
        row.update(rd.image_scores(gt, pred, hard))
        row.update(direction_ours(rd, bx, by, gt_hsv, hard))
        new_rows.append(row)
        print(
            f"[PyLorentz] {stem} 方向精度={row['direction_accuracy']:.4f} "
            f"角度误差={row['angle_mae_deg']:.2f} deg",
            flush=True,
        )

    workbook = openpyxl.load_workbook(OUT_ROOT / "factor_table.xlsx")
    sheet = workbook.active
    existing = {str(row[0].value) for row in sheet.iter_rows(min_row=2) if row[0].value is not None}
    for row in table_rows:
        if row[0] not in existing:
            sheet.append(row)
    workbook.save(OUT_ROOT / "factor_table.xlsx")
    workbook.close()

    import csv

    csv_path = metrics_dir / "metrics.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        kept = [row for row in reader if row["filename"] not in set(stems)]
    kept.extend({key: row.get(key, "") for key in fieldnames} for row in new_rows)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept)

    numeric = []
    for row in kept:
        item = dict(row)
        for key, value in list(item.items()):
            if key in {"filename", "Shape", "Shaperation", "DMI_type"}:
                continue
            if value in ("", None):
                item[key] = None
                continue
            item[key] = float(value)
        numeric.append(item)
    metric_keys = [
        "mse",
        "psnr",
        "ssim",
        "mse_fg",
        "psnr_fg",
        "ssim_fg",
        "angle_mae_deg",
        "direction_accuracy",
        "acc_Bx",
        "acc_By",
    ]
    summary["n_requested"] = len(numeric)
    summary["n_reconstructed"] = len(numeric)
    summary["n_compared"] = len(numeric)
    summary["metrics_mean"] = {key: rd.finite_mean([row.get(key) for row in numeric]) for key in metric_keys}
    summary["metrics_median"] = {key: rd.finite_median([row.get(key) for row in numeric]) for key in metric_keys}
    summary["metrics_mean_tie_regime"] = {
        key: rd.finite_mean([row.get(key) for row in numeric if rd._in_tie_regime(row)]) for key in metric_keys
    }
    summary["metrics_median_tie_regime"] = {
        key: rd.finite_median([row.get(key) for row in numeric if rd._in_tie_regime(row)]) for key in metric_keys
    }
    summary["n_tie_regime"] = sum(1 for row in numeric if rd._in_tie_regime(row))
    summary["colorwheel"] = colorwheel_record()
    summary["n_inner_potential_0"] = sum(1 for row in numeric if row.get("InnerPotential") == 0)
    summary["metrics_mean_inner_potential_0"] = {
        key: rd.finite_mean([row.get(key) for row in numeric if row.get("InnerPotential") == 0]) for key in metric_keys
    }
    summary["metrics_median_inner_potential_0"] = {
        key: rd.finite_median([row.get(key) for row in numeric if row.get("InnerPotential") == 0])
        for key in metric_keys
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已补入 {len(new_rows)} 组，metrics 现有 {len(numeric)} 行", flush=True)
    return 0


def recolor_existing() -> int:
    """用已保存的感应和固定色轮重画全部磁畴，并重算指标。"""
    import csv

    import numpy as np
    from matplotlib import colors
    from PIL import Image

    rd = load_reconstruct()
    save_dir = OUT_ROOT / "domains"
    metrics_dir = OUT_ROOT / "metrics"
    input_dir = OUT_ROOT / "input"
    csv_path = metrics_dir / "metrics.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    updated = []
    for row in rows:
        stem = row["filename"]
        induction = np.load(save_dir / "induction" / f"{stem}.npz")
        bx = induction["Bx"]
        by = induction["By"]
        hard = induction["mask"].astype(bool)
        pred = render_ours(rd, bx, by, hard)
        Image.fromarray(pred, mode="RGB").save(save_dir / f"{stem}.png")
        under = rd.load_gray(input_dir / "underfocus" / f"{stem}.png")
        infocus = rd.load_gray(input_dir / "infocus" / f"{stem}.png")
        over = rd.load_gray(input_dir / "overfocus" / f"{stem}.png")
        gt = rd.load_rgb(input_dir / "magnetization" / f"{stem}.png")
        gt_hsv = colors.rgb_to_hsv(gt.astype(np.float64) / 255.0)
        comparison = metrics_dir / "comparisons" / f"{stem}.png"
        temporary = comparison.with_suffix(".tmp.png")
        rd.save_comparison(temporary, under, infocus, over, pred, gt)
        temporary.replace(comparison)
        row.update(rd.image_scores(gt, pred, hard))
        row.update(direction_ours(rd, bx, by, gt_hsv, hard))
        updated.append({key: row.get(key, "") for key in fieldnames})
        print(
            f"[色轮] {stem} 方向精度={row['direction_accuracy']:.4f} "
            f"角度误差={row['angle_mae_deg']:.2f} deg",
            flush=True,
        )
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(updated)
    summary_path = metrics_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    numeric = []
    for row in updated:
        item = dict(row)
        for key, value in list(item.items()):
            if key in {"filename", "Shape", "Shaperation", "DMI_type"}:
                continue
            item[key] = None if value in ("", None) else float(value)
        numeric.append(item)
    metric_keys = [
        "mse",
        "psnr",
        "ssim",
        "mse_fg",
        "psnr_fg",
        "ssim_fg",
        "angle_mae_deg",
        "direction_accuracy",
        "acc_Bx",
        "acc_By",
    ]
    summary["metrics_mean"] = {key: rd.finite_mean([row.get(key) for row in numeric]) for key in metric_keys}
    summary["metrics_median"] = {key: rd.finite_median([row.get(key) for row in numeric]) for key in metric_keys}
    summary["metrics_mean_tie_regime"] = {
        key: rd.finite_mean([row.get(key) for row in numeric if rd._in_tie_regime(row)]) for key in metric_keys
    }
    summary["metrics_median_tie_regime"] = {
        key: rd.finite_median([row.get(key) for row in numeric if rd._in_tie_regime(row)]) for key in metric_keys
    }
    summary["n_tie_regime"] = sum(1 for row in numeric if rd._in_tie_regime(row))
    summary["n_inner_potential_0"] = sum(1 for row in numeric if row.get("InnerPotential") == 0)
    summary["metrics_mean_inner_potential_0"] = {
        key: rd.finite_mean([row.get(key) for row in numeric if row.get("InnerPotential") == 0]) for key in metric_keys
    }
    summary["metrics_median_inner_potential_0"] = {
        key: rd.finite_median([row.get(key) for row in numeric if row.get("InnerPotential") == 0])
        for key in metric_keys
    }
    summary["colorwheel"] = colorwheel_record()
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已按固定色轮重画 {len(updated)} 组", flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--append":
        raise SystemExit(append_reconstructions(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "--recolor":
        raise SystemExit(recolor_existing())
    raise SystemExit(main())
