"""
用纯 PyLorentz（CTF 线性化 + TIE）对 LLG 测试集做磁畴彩图重建。

数据按 datasets_set/all_LLG_split.csv 索引，与 paper1 / paper2 使用同一测试集。
成像条件与生成这些模拟图时相同：200 kV，离焦 ±100 μm，2 nm/pixel，球差 1 mm。

这套模拟磁畴的色相是 (atan2(-My, Mx)+π)/(2π)。TIE 得到的 atan2(By, Bx)
与 atan2(My, Mx) 对齐，因此着色使用镜像后再转 180°，亮度按磁畴真值的
1-|Mz| 曲线从感应强度估计。不要改用实验测试集 results/domains 的 90.02°。

环境：python
"""
from __future__ import annotations

import argparse
import csv
import sys
import traceback
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
DEFAULT_SPLIT_CSV = HERE.parent / "datasets_set" / "all_LLG_split.csv"
DEFAULT_RESULTS = HERE / "results"
PYLORENTZ_ROOT = Path(__file__).resolve().parent
MUMX_RECON_DIR = Path(__file__).resolve().parent

if str(PYLORENTZ_ROOT) not in sys.path:
    sys.path.insert(0, str(PYLORENTZ_ROOT))
if str(MUMX_RECON_DIR) not in sys.path:
    sys.path.insert(0, str(MUMX_RECON_DIR))

import reconstruct_domains as rd  # noqa: E402
from reconstruct_domains import (  # noqa: E402
    focus_correlation,
    linearize_defocus_pair,
    load_gray,
    load_rgb,
    reconstruct_one,
    specimen_masks,
)
from run_reconstruct import OURS_MIRROR, OURS_OFFSET_RAD, render_ours  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="PyLorentz TIE evaluate on the LLG test split")
    p.add_argument("--split_csv", type=str, default=str(DEFAULT_SPLIT_CSV))
    p.add_argument("--results_dir", type=str, default=str(DEFAULT_RESULTS))
    p.add_argument("--name", type=str, default="pylorentz_tie")
    p.add_argument("--phase", type=str, default="test", choices=("train", "val", "test"))
    p.add_argument("--max_samples", type=int, default=0, help="0 = 该划分全部样本")
    p.add_argument("--defocus-nm", type=float, default=1.0e5)
    p.add_argument("--scale", type=float, default=2.0)
    p.add_argument("--beam-kv", type=float, default=200.0)
    p.add_argument("--qc", type=float, default=0.0)
    p.add_argument("--cs-mm", type=float, default=1.0)
    p.add_argument("--ctf", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--sym", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save_real", action="store_true")
    return p.parse_args()


def load_split_rows(split_csv: Path, phase: str, max_samples: int) -> list[dict]:
    rows = []
    with split_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"dataset", "images_dir", "id", "split"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"{split_csv} missing columns: {sorted(missing)}")
        for row in reader:
            if row["split"] == phase:
                rows.append(row)
    rows.sort(key=lambda item: (item["dataset"], item["id"]))
    if max_samples and max_samples > 0:
        rows = rows[:max_samples]
    if not rows:
        raise RuntimeError(f"No samples for split={phase} in {split_csv}")
    return rows


def compute_metrics_01(pred_u8: np.ndarray, gt_u8: np.ndarray):
    """与 paper1/paper2 evaluate 一致：RGB 归一化到 [0,1] 再算 MSE/MAE/PSNR/SSIM。"""
    if gt_u8.shape[:2] != pred_u8.shape[:2]:
        gt_u8 = np.asarray(
            Image.fromarray(gt_u8).resize((pred_u8.shape[1], pred_u8.shape[0]), Image.Resampling.NEAREST)
        )
    pred = pred_u8.astype(np.float64) / 255.0
    gt = gt_u8.astype(np.float64) / 255.0
    mse = float(mean_squared_error(gt, pred))
    mae = float(np.mean(np.abs(gt - pred)))
    psnr = 99.0 if mse == 0 else float(peak_signal_noise_ratio(gt, pred, data_range=1.0))
    ssim = float(structural_similarity(gt, pred, channel_axis=-1, data_range=1.0))
    return mse, mae, psnr, ssim


def main() -> int:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    args = parse_args()

    split_csv = Path(args.split_csv).resolve()
    samples = load_split_rows(split_csv, args.phase, args.max_samples)
    out_root = Path(args.results_dir) / args.name / f"{args.phase}_eval"
    pred_dir = out_root / "pred_color"
    real_dir = out_root / "real_color"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if args.save_real:
        real_dir.mkdir(parents=True, exist_ok=True)

    beam_v = float(args.beam_kv) * 1000.0
    print(f"split_csv: {split_csv}")
    print(f"n_samples: {len(samples)} | phase={args.phase}")
    print(
        f"TIE: defocus=±{args.defocus_nm:.3g} nm, scale={args.scale} nm/pix, "
        f"beam={args.beam_kv} kV, Cs={args.cs_mm} mm, qc={args.qc:g}, sym={args.sym}, ctf={args.ctf}"
    )
    print(f"colorwheel: mirror={OURS_MIRROR}, offset_rad={OURS_OFFSET_RAD} (180 deg)")
    print(f"output: {out_root}")

    rows = []
    mse_list, mae_list, psnr_list, ssim_list = [], [], [], []
    failures = []

    for idx, sample in enumerate(tqdm(samples, desc="PyLorentz TIE")):
        sid = sample["id"]
        img_dir = Path(sample["images_dir"])
        path_i = img_dir / f"{sid}_infocus.png"
        path_o = img_dir / f"{sid}_overfocus.png"
        path_u = img_dir / f"{sid}_underfocus.png"
        path_c = img_dir / f"{sid}_domain.png"
        try:
            under = load_gray(path_u)
            infocus = load_gray(path_i)
            over = load_gray(path_o)
            if not (under.shape == infocus.shape == over.shape):
                raise ValueError(f"shape mismatch under{under.shape} in{infocus.shape} over{over.shape}")

            hard, soft = specimen_masks(infocus)
            under_use, over_use = under, over
            if args.ctf:
                under_use, over_use = linearize_defocus_pair(
                    under,
                    over,
                    scale=args.scale,
                    defocus_nm=args.defocus_nm,
                    beam_v=beam_v,
                    cs_nm=args.cs_mm * 1.0e6,
                )
            bx, by, phase = reconstruct_one(
                under_use,
                infocus,
                over_use,
                soft,
                scale=args.scale,
                defocus_nm=args.defocus_nm,
                beam_v=beam_v,
                qc=args.qc,
                sym=args.sym,
            )
            if not (np.any(np.isfinite(bx)) and np.any(np.isfinite(by))):
                raise RuntimeError("non-finite reconstruction")

            pred = render_ours(rd, bx, by, hard)
            Image.fromarray(pred, mode="RGB").save(pred_dir / f"{sid}_fake_B.png")

            gt = load_rgb(path_c)
            mse, mae, psnr, ssim = compute_metrics_01(pred, gt)
            mse_list.append(mse)
            mae_list.append(mae)
            psnr_list.append(psnr)
            ssim_list.append(ssim)
            rows.append(
                {
                    "idx": idx,
                    "id": sid,
                    "dataset": sample["dataset"],
                    "path": str(path_i),
                    "focus_corr": f"{focus_correlation(over, under):.8f}",
                    "MSE": f"{mse:.8f}",
                    "MAE": f"{mae:.8f}",
                    "PSNR": f"{psnr:.6f}",
                    "SSIM": f"{ssim:.6f}",
                }
            )
            if args.save_real:
                if gt.shape[:2] != pred.shape[:2]:
                    gt = np.asarray(
                        Image.fromarray(gt).resize((pred.shape[1], pred.shape[0]), Image.Resampling.NEAREST)
                    )
                Image.fromarray(gt, mode="RGB").save(real_dir / f"{sid}_real_B.png")
        except Exception as exc:  # noqa: BLE001
            failures.append({"idx": idx, "id": sid, "error": f"{type(exc).__name__}: {exc}"})
            tqdm.write(f"FAIL {sample['dataset']} {sid}: {exc}")

        done = idx + 1
        if (done % 500 == 0 or done == len(samples)) and mse_list:
            tqdm.write(
                f"[{done}/{len(samples)}] compared={len(mse_list)} "
                f"last MSE={mse_list[-1]:.6f} MAE={mae_list[-1]:.6f} "
                f"PSNR={psnr_list[-1]:.3f} SSIM={ssim_list[-1]:.4f}"
            )

    csv_path = out_root / "metrics_per_sample.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["idx", "id", "dataset", "path", "focus_corr", "MSE", "MAE", "PSNR", "SSIM"],
        )
        writer.writeheader()
        writer.writerows(rows)

    n_ok = len(mse_list)
    report_path = out_root / "metrics_summary.txt"
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write("PyLorentz TIE LTEM Evaluation Report\n")
        handle.write("=" * 50 + "\n")
        handle.write(f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        handle.write("method: CTF linearization + PyLorentz TIE (pure physics)\n")
        handle.write(f"pylorentz_root: {PYLORENTZ_ROOT}\n")
        handle.write(f"split_csv: {split_csv}\n")
        handle.write(f"phase: {args.phase}\n")
        handle.write(f"n_requested: {len(samples)}\n")
        handle.write(f"n_success: {len(rows)}\n")
        handle.write(f"n_compared: {n_ok}\n")
        handle.write(f"n_failed: {len(failures)}\n")
        handle.write(
            f"tie_params: defocus_nm=±{args.defocus_nm}, scale={args.scale}, "
            f"beam_kV={args.beam_kv}, cs_mm={args.cs_mm}, qc={args.qc}, ctf={args.ctf}, sym={args.sym}\n"
        )
        handle.write(
            f"colorwheel: mirror={OURS_MIRROR}, offset_deg=180, "
            "brightness=color_magnetization 1-|Mz| curve\n"
        )
        handle.write("-" * 50 + "\n")
        if n_ok:
            handle.write(f"Average MSE : {float(np.mean(mse_list)):.8f}  (std {float(np.std(mse_list)):.8f})\n")
            handle.write(f"Average MAE : {float(np.mean(mae_list)):.8f}  (std {float(np.std(mae_list)):.8f})\n")
            handle.write(f"Average PSNR: {float(np.mean(psnr_list)):.6f} dB  (std {float(np.std(psnr_list)):.6f})\n")
            handle.write(f"Average SSIM: {float(np.mean(ssim_list)):.6f}  (std {float(np.std(ssim_list)):.6f})\n")
        else:
            handle.write("No GT comparisons available.\n")
        handle.write("-" * 50 + "\n")
        handle.write(f"pred images: {pred_dir}\n")
        handle.write(f"csv: {csv_path}\n")
        handle.write("Notes: metrics on denormalized RGB in [0,1] vs GT color (same as SIPRAD/CNN eval).\n")
        if failures:
            handle.write("\nFailures (first 50):\n")
            for item in failures[:50]:
                handle.write(f"  {item['id']}: {item['error']}\n")

    print("=" * 50)
    print(f"success={len(rows)} failed={len(failures)} compared={n_ok}")
    if n_ok:
        print(f"Average MSE : {float(np.mean(mse_list)):.8f}")
        print(f"Average MAE : {float(np.mean(mae_list)):.8f}")
        print(f"Average PSNR: {float(np.mean(psnr_list)):.6f} dB")
        print(f"Average SSIM: {float(np.mean(ssim_list)):.6f}")
    print(f"CSV: {csv_path}")
    print(f"Report: {report_path}")
    print(f"Predictions: {pred_dir}")
    return 0 if not failures else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
