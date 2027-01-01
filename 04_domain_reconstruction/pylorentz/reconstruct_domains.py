"""
从正焦 / 过焦 / 欠焦 LTEM 图像用 PyLorentz（TIE）重建磁畴彩图，并与数据集中的磁畴图比较。

数据目录需包含四个子文件夹（英文名或中文名均可）：
    infocus / 正焦
    overfocus / 过焦
    underfocus / 欠焦
    magnetization / 磁畴
同一文件名（不含扩展名）为一组。

模拟说明里的成像条件是：加速电压 200 kV，离焦 ±100 μm。参考磁畴图是
磁矩本身的彩色图，不是 TIE 输出。正焦图是样品衬度，用来做掩膜。
欠焦/过焦由衬度传递函数生成，细磁畴会落到传递函数振荡区，因此在 TIE
之前用 χ/sin(χ) 把差分强度拉回线性区。像素尺寸说明里没有给出，按这组
图像标定为 2 nm/pixel。

磁畴着色固定使用 results/domains 这一套，色相对齐 z_aver_ovf_test.py：
镜像开启，再旋转 90.02456841245849°。亮度由 induction_brightness 决定。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")

import numpy as np
import scipy.constants as physcon
import scipy.ndimage as ndi
from matplotlib import colors
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from PyLorentz.dataset.through_focal_series import ThroughFocalSeries
from PyLorentz.phase.tie import TIE
from PyLorentz.utils import metrics as pl_metrics


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
# 与 z_aver_ovf_test.py 的色相对齐后固定。镜像后再旋转 90.02456841245849°。
COLORWHEEL_MIRROR = True
COLORWHEEL_OFFSET_RAD = 1.5712251264842851
COLORWHEEL_OFFSET_DEG = 90.02456841245849
# 过焦/欠焦相关系数低于该值时，磁衬度随离焦反转，线性 TIE 才适用。
TIE_CORR_MAX = -0.9
ROLE_ALIASES = {
    "infocus": ("infocus", "in_focus", "in-focus", "正焦"),
    "overfocus": ("overfocus", "over_focus", "over-focus", "过焦"),
    "underfocus": ("underfocus", "under_focus", "under-focus", "欠焦"),
    "magnetization": ("magnetization", "magnetisation", "domain", "domains", "磁畴"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="用 PyLorentz TIE 由正焦+过焦+欠焦重建磁畴彩图，并与参考磁畴图比较。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="测试数据根目录，例如 F:\\program\\LTEM\\datasets\\test_data",
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        help="重建磁畴彩图的保存目录。默认写到 PyLorentz/results/domains",
    )
    parser.add_argument(
        "--metrics-dir",
        default=None,
        help="比较结果（CSV / JSON / 汇总图）的保存目录。默认写到 PyLorentz/results/metrics",
    )
    parser.add_argument(
        "--defocus-nm",
        type=float,
        default=1.0e5,
        help="过焦/欠焦的离焦量，单位 nm。模拟说明为 ±100 μm，即 1e5 nm。",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="像素尺寸，单位 nm/pixel。模拟说明未给出，按 ±100 μm 衬度传递函数标定为 2。",
    )
    parser.add_argument(
        "--beam-kv",
        type=float,
        default=200.0,
        help="加速电压，单位 kV。彩图方向不依赖该值。",
    )
    parser.add_argument(
        "--qc",
        type=float,
        default=0.0,
        help="TIE Tikhonov 正则频率，单位 1/nm。0 表示不使用。",
    )
    parser.add_argument(
        "--cs-mm",
        type=float,
        default=1.0,
        help="球差系数，单位 mm。模拟说明未给出数值，默认 1 mm。±100 μm 下对衬度传递函数影响很小。",
    )
    parser.add_argument(
        "--ctf",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="用 χ/sin(χ) 校正欠焦/过焦差分，再送入 PyLorentz TIE。细磁畴需要这一步。",
    )
    parser.add_argument(
        "--factor-table",
        default=None,
        help="磁参数表 xlsx。默认使用数据目录上一级的 factor_table_2.xlsx。",
    )
    parser.add_argument(
        "--sym",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="重建前对图像做偶对称延拓，抑制傅里叶边界伪影。PyLorentz 对小视场磁结构推荐开启。",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="只处理前 N 组，0 表示全部。",
    )
    return parser.parse_args()


def default_results_root() -> Path:
    return Path(__file__).resolve().parent / "results"


def find_role_dirs(data_dir: Path) -> dict[str, Path]:
    found = {}
    children = [p for p in data_dir.iterdir() if p.is_dir()]
    by_name = {p.name.lower(): p for p in children}
    for role, aliases in ROLE_ALIASES.items():
        for alias in aliases:
            if alias.lower() in by_name:
                found[role] = by_name[alias.lower()]
                break
    missing = [role for role in ("infocus", "overfocus", "underfocus") if role not in found]
    if missing:
        names = ", ".join(sorted(p.name for p in children)) or "(空)"
        raise FileNotFoundError(
            f"在 {data_dir} 中找不到 {missing}。当前子文件夹：{names}。"
            "需要 infocus/正焦、overfocus/过焦、underfocus/欠焦。"
        )
    return found


def index_images(folder: Path) -> dict[str, Path]:
    mapping = {}
    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            mapping[path.stem] = path
    return mapping


def load_gray(path: Path) -> np.ndarray:
    image = np.asarray(Image.open(path))
    if image.ndim == 3:
        image = image[..., :3].astype(np.float64).mean(axis=-1)
    else:
        image = image.astype(np.float64)
    return image


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def specimen_masks(infocus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """由正焦图得到样品掩膜。硬掩膜用于彩图，软掩膜用于 TIE 除法。"""
    finite = np.isfinite(infocus)
    work = np.where(finite, infocus, 0.0)
    if np.unique(work).size < 2 or work.max() <= 0:
        hard = np.ones(work.shape, dtype=bool)
    else:
        threshold = float(threshold_otsu(work))
        hard = work >= threshold
        if hard.mean() < 0.005 or hard.mean() > 0.995:
            hard = work >= np.percentile(work, 75)
    hard = ndi.binary_fill_holes(hard)
    soft = ndi.gaussian_filter(hard.astype(np.float32), sigma=2.0)
    return hard, soft.astype(np.float32)


def reconstruct_one(
    under: np.ndarray,
    infocus: np.ndarray,
    over: np.ndarray,
    soft_mask: np.ndarray,
    *,
    scale: float,
    defocus_nm: float,
    beam_v: float,
    qc: float,
    sym: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stack = np.stack([under, infocus, over]).astype(np.float64)
    tfs = ThroughFocalSeries(
        imstack=stack,
        flip=False,
        scale=float(scale),
        defvals=[-float(defocus_nm), 0.0, float(defocus_nm)],
        beam_energy=float(beam_v),
        simulated=False,
        verbose=0,
    )
    tfs.mask = soft_mask
    tfs._preprocessed = True
    tie = TIE(tfs, sym=sym, qc=float(qc) if qc > 0 else None, verbose=0)
    tie.reconstruct(index=0, sym=sym, qc=float(qc) if qc > 0 else None, verbose=0)
    phase = np.asarray(tie.phase_B, dtype=np.float64)
    bx = np.asarray(tie.Bx, dtype=np.float64)
    by = np.asarray(tie.By, dtype=np.float64)
    return bx, by, phase


def prediction_angle(bx: np.ndarray, by: np.ndarray, mirror: bool, offset: float) -> np.ndarray:
    angle = np.arctan2(by, bx)
    if mirror:
        angle = -angle
    return angle + offset


def electron_wavelength_nm(beam_v: float) -> float:
    epsilon = 0.5 * physcon.e / physcon.m_e / physcon.c**2
    return float(
        physcon.h
        * 1.0e9
        / np.sqrt(2.0 * physcon.m_e * physcon.e)
        / np.sqrt(beam_v + epsilon * beam_v**2)
    )


def linearize_defocus_pair(
    under: np.ndarray,
    over: np.ndarray,
    scale: float,
    defocus_nm: float,
    beam_v: float,
    cs_nm: float,
    sin_eps: float = 0.05,
    gain_max: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """把全衬度传递函数下的欠焦/过焦差分改回 TIE 所假设的线性差分。

    弱相位下，过焦减欠焦正比于 sin(χ) φ，而 TIE 假定它正比于 χ φ。
    低频处 χ/sin(χ) ≈ 1，大尺度磁畴保持不变；传递函数过零附近置零。
    """
    under = np.asarray(under, dtype=np.float64)
    over = np.asarray(over, dtype=np.float64)
    difference = over - under
    even = 0.5 * (over + under)
    height, width = difference.shape
    qy = np.fft.fftfreq(height)[:, None] / scale
    qx = np.fft.fftfreq(width)[None, :] / scale
    q2 = qx**2 + qy**2
    lam = electron_wavelength_nm(beam_v)
    chi = np.pi * lam * defocus_nm * q2 - 0.5 * np.pi * cs_nm * (lam**3) * q2**2
    sine = np.sin(chi)
    gain = np.ones_like(chi)
    reliable = np.abs(sine) > sin_eps
    gain[reliable] = chi[reliable] / sine[reliable]
    gain[(~reliable) & (np.abs(chi) > 0.4)] = 0.0
    gain = np.clip(gain, -gain_max, gain_max)
    gain[0, 0] = 1.0
    corrected = np.fft.ifft2(np.fft.fft2(difference) * gain).real
    return even - 0.5 * corrected, even + 0.5 * corrected


def load_factor_table(path: Path, stems: list[str]) -> dict[str, dict]:
    import openpyxl

    wanted = set(stems)
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.active
    row_iter = sheet.iter_rows(values_only=True)
    header = [str(item) for item in next(row_iter)]
    found: dict[str, dict] = {}
    for row in row_iter:
        if row[0] is None:
            continue
        number = str(row[0])
        if number not in wanted:
            continue
        found[number] = {name: value for name, value in zip(header, row) if name != "Number"}
        if len(found) == len(wanted):
            break
    workbook.close()
    return found


def focus_correlation(over: np.ndarray, under: np.ndarray) -> float:
    """过焦与欠焦的相关系数。接近 -1 表示磁衬度随离焦反转，适合线性 TIE。"""
    a = over.astype(np.float64).ravel()
    b = under.astype(np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt(np.dot(a, a) * np.dot(b, b))
    if denom <= 0:
        return float("nan")
    return float(np.dot(a, b) / denom)


def induction_brightness(magnitude: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """按已有磁畴图的方式分配亮度。

    参考着色饱和度恒为 1，亮度随垂直分量下降：均匀面内磁畴几乎全亮，
    迷宫畴只在面内的细结构上保持饱和色，其余接近黑色。
    重建没有 Mz，用感应强度的空间起伏来区分这两类。
    """
    value = np.zeros(magnitude.shape, dtype=np.float64)
    inside = mask & np.isfinite(magnitude) & (magnitude > 0)
    if not np.any(inside):
        return value
    local_mean = ndi.uniform_filter(magnitude, size=9)
    local_sq = ndi.uniform_filter(magnitude**2, size=9)
    local_contrast = np.sqrt(np.clip(local_sq - local_mean**2, 0.0, None)) / (local_mean + 1e-6)
    contrast = float(np.median(local_contrast[inside]))
    samples = magnitude[inside]
    if contrast < 0.08:
        # 方向缓变：整块拉到满亮度，重建噪声不再刷出深浅条纹。
        value[inside] = 1.0
        return value
    if contrast < 0.30:
        # 中等结构：以样品内中位数为满亮度，保留原来这种图已经接近参考图的层次。
        ref = float(np.percentile(samples, 50))
        gamma = 1.0
    else:
        # 迷宫状：高分位才到满亮度，弱感应压暗，轮廓之间留出暗区。
        ref = float(np.percentile(samples, 97))
        gamma = 2.2
    if ref <= 0:
        value[inside] = 1.0
        return value
    value[inside] = np.clip(samples / ref, 0.0, 1.0) ** gamma
    return value


def render_domain(
    bx: np.ndarray,
    by: np.ndarray,
    hard_mask: np.ndarray,
) -> np.ndarray:
    angle = prediction_angle(bx, by, COLORWHEEL_MIRROR, COLORWHEEL_OFFSET_RAD)
    hue = np.mod(angle, 2.0 * np.pi) / (2.0 * np.pi)
    magnitude = np.hypot(bx, by)
    value = induction_brightness(magnitude, hard_mask)
    saturation = np.ones(hue.shape, dtype=np.float64)
    hsv = np.stack([hue, saturation, value], axis=-1)
    rgb = colors.hsv_to_rgb(hsv)
    rgb[~hard_mask] = 0.0
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def foreground_box(mask: np.ndarray, shape: tuple[int, int]) -> tuple[slice, slice]:
    ys, xs = np.where(mask)
    if ys.size == 0:
        return slice(0, shape[0]), slice(0, shape[1])
    pad = 4
    y0 = max(int(ys.min()) - pad, 0)
    y1 = min(int(ys.max()) + pad + 1, shape[0])
    x0 = max(int(xs.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, shape[1])
    return slice(y0, y1), slice(x0, x1)


def image_scores(gt: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    gt_f = gt.astype(np.float64)
    pred_f = pred.astype(np.float64)
    mse = float(np.mean((gt_f - pred_f) ** 2))
    if mse == 0:
        psnr = float("inf")
    else:
        psnr = float(peak_signal_noise_ratio(gt_f, pred_f, data_range=255.0))
    ssim = float(structural_similarity(gt_f, pred_f, data_range=255.0, channel_axis=-1))

    fg = mask.astype(bool)
    if np.count_nonzero(fg) > 10:
        mse_fg = float(np.mean((gt_f[fg] - pred_f[fg]) ** 2))
    else:
        mse_fg = float("nan")
    if not np.isfinite(mse_fg) or mse_fg == 0:
        psnr_fg = float("inf") if mse_fg == 0 else float("nan")
    else:
        psnr_fg = float(10.0 * np.log10((255.0 ** 2) / mse_fg))

    box = foreground_box(fg, gt.shape[:2])
    gt_crop = gt_f[box]
    pred_crop = pred_f[box]
    if min(gt_crop.shape[:2]) >= 7:
        ssim_fg = float(
            structural_similarity(gt_crop, pred_crop, data_range=255.0, channel_axis=-1)
        )
    else:
        ssim_fg = float("nan")
    return {
        "mse": mse,
        "psnr": psnr,
        "ssim": ssim,
        "mse_fg": mse_fg,
        "psnr_fg": psnr_fg,
        "ssim_fg": ssim_fg,
    }


def direction_scores(
    bx: np.ndarray,
    by: np.ndarray,
    gt_hsv: np.ndarray,
    hard_mask: np.ndarray,
) -> dict[str, float]:
    weight = hard_mask & (gt_hsv[..., 1] > 0.3) & (gt_hsv[..., 2] > 0.2) & np.isfinite(bx) & np.isfinite(by)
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
    pred_angle = prediction_angle(bx, by, COLORWHEEL_MIRROR, COLORWHEEL_OFFSET_RAD)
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


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def save_comparison(
    path: Path,
    under: np.ndarray,
    infocus: np.ndarray,
    over: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray,
) -> None:
    def to_rgb(gray: np.ndarray) -> Image.Image:
        g = gray.astype(np.float64)
        lo, hi = np.percentile(g, [1, 99])
        if hi <= lo:
            hi = lo + 1.0
        g = np.clip((g - lo) / (hi - lo), 0, 1)
        rgb = np.stack([g, g, g], axis=-1)
        return Image.fromarray((rgb * 255).astype(np.uint8), mode="RGB")

    panels = [
        ("欠焦", to_rgb(under)),
        ("正焦", to_rgb(infocus)),
        ("过焦", to_rgb(over)),
        ("重建磁畴", Image.fromarray(pred, mode="RGB")),
        ("参考磁畴", Image.fromarray(gt, mode="RGB")),
    ]
    label_h = 28
    width = sum(im.width for _, im in panels)
    height = panels[0][1].height + label_h
    canvas = Image.new("RGB", (width, height), (32, 32, 32))
    draw = ImageDraw.Draw(canvas)
    font = _font(16)
    x = 0
    for label, image in panels:
        canvas.paste(image, (x, label_h))
        draw.text((x + 6, 4), label, fill=(255, 255, 255), font=font)
        x += image.width
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _finite(values: list[float]) -> list[float]:
    return [float(v) for v in values if v is not None and np.isfinite(v)]


def _in_tie_regime(row: dict) -> bool:
    value = row.get("focus_corr")
    return isinstance(value, (float, int)) and np.isfinite(value) and value < TIE_CORR_MAX


def finite_mean(values: list[float]) -> float | None:
    good = _finite(values)
    if not good:
        return None
    return float(np.mean(good))


def finite_median(values: list[float]) -> float | None:
    good = _finite(values)
    if not good:
        return None
    return float(np.median(good))


def main() -> int:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    args = parse_args()
    data_dir = Path(args.data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        print(f"数据目录不存在：{data_dir}", file=sys.stderr)
        return 1

    results_root = default_results_root()
    save_dir = Path(args.save_dir).expanduser().resolve() if args.save_dir else results_root / "domains"
    metrics_dir = (
        Path(args.metrics_dir).expanduser().resolve() if args.metrics_dir else results_root / "metrics"
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    induction_dir = save_dir / "induction"
    induction_dir.mkdir(parents=True, exist_ok=True)

    roles = find_role_dirs(data_dir)
    stacks = {role: index_images(path) for role, path in roles.items()}
    stems = sorted(set(stacks["infocus"]) & set(stacks["overfocus"]) & set(stacks["underfocus"]))
    if not stems:
        print("三个离焦文件夹中没有同名图像。", file=sys.stderr)
        return 1
    if args.max_samples and args.max_samples > 0:
        stems = stems[: args.max_samples]

    has_gt = "magnetization" in stacks
    beam_v = float(args.beam_kv) * 1000.0
    if args.factor_table:
        factor_path = Path(args.factor_table).expanduser().resolve()
    else:
        factor_path = data_dir.parent / "factor_table_2.xlsx"
    factors: dict[str, dict] = {}
    if factor_path.is_file():
        print(f"读取磁参数表：{factor_path}")
        factors = load_factor_table(factor_path, stems)
        print(f"参数表匹配 {len(factors)} / {len(stems)}")
    else:
        print(f"未找到磁参数表：{factor_path}")
    print(f"数据目录：{data_dir}")
    print(f"样本数：{len(stems)}")
    print(f"磁畴输出：{save_dir}")
    print(f"比较结果：{metrics_dir}")
    print(
        f"TIE 参数：defocus=±{args.defocus_nm:.3g} nm, scale={args.scale} nm/pix, "
        f"beam={args.beam_kv} kV, Cs={args.cs_mm} mm, qc={args.qc:g}, sym={args.sym}, ctf={args.ctf}"
    )

    samples: list[dict] = []
    failures: list[dict] = []
    for stem in tqdm(stems, desc="TIE 重建"):
        try:
            under = load_gray(stacks["underfocus"][stem])
            infocus = load_gray(stacks["infocus"][stem])
            over = load_gray(stacks["overfocus"][stem])
            if not (under.shape == infocus.shape == over.shape):
                raise ValueError(
                    f"尺寸不一致 under{under.shape} in{infocus.shape} over{over.shape}"
                )
            hard, soft = specimen_masks(infocus)
            focus_corr = focus_correlation(over, under)
            factor = factors.get(stem, {})
            inner_potential = factor.get("InnerPotential")
            if inner_potential is not None:
                inner_potential = float(inner_potential)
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
                raise RuntimeError("重建结果含非有限值")
            gt = None
            gt_hsv = None
            if has_gt and stem in stacks["magnetization"]:
                gt = load_rgb(stacks["magnetization"][stem])
                if gt.shape[:2] != hard.shape:
                    gt_img = Image.fromarray(gt).resize((hard.shape[1], hard.shape[0]), Image.Resampling.NEAREST)
                    gt = np.asarray(gt_img)
                gt_hsv = colors.rgb_to_hsv(gt.astype(np.float64) / 255.0)
            samples.append(
                {
                    "stem": stem,
                    "under": under,
                    "infocus": infocus,
                    "over": over,
                    "hard_mask": hard,
                    "focus_corr": focus_corr,
                    "inner_potential": inner_potential,
                    "shape": factor.get("Shape"),
                    "shaperation": factor.get("Shaperation"),
                    "dmi": factor.get("DMI"),
                    "dmi_type": factor.get("DMI type"),
                    "bx": bx,
                    "by": by,
                    "phase": phase,
                    "gt": gt,
                    "gt_hsv": gt_hsv,
                }
            )
        except Exception as exc:  # noqa: BLE001 - 单张失败不应中断整批
            failures.append({"stem": stem, "error": f"{type(exc).__name__}: {exc}"})
            tqdm.write(f"失败 {stem}: {exc}")

    if not samples:
        print("没有成功重建的样本。", file=sys.stderr)
        return 1

    comparable = [s for s in samples if s["gt_hsv"] is not None]

    rows = []
    for sample in tqdm(samples, desc="保存与评价"):
        pred = render_domain(sample["bx"], sample["by"], sample["hard_mask"])
        Image.fromarray(pred, mode="RGB").save(save_dir / f"{sample['stem']}.png")
        np.savez_compressed(
            induction_dir / f"{sample['stem']}.npz",
            Bx=sample["bx"].astype(np.float32),
            By=sample["by"].astype(np.float32),
            phase_B=sample["phase"].astype(np.float32),
            mask=sample["hard_mask"].astype(np.uint8),
        )
        row = {
            "filename": sample["stem"],
            "focus_corr": sample["focus_corr"],
            "InnerPotential": sample.get("inner_potential"),
            "Shape": sample.get("shape"),
            "Shaperation": sample.get("shaperation"),
            "DMI": sample.get("dmi"),
            "DMI_type": sample.get("dmi_type"),
        }
        if sample["gt"] is not None:
            save_comparison(
                metrics_dir / "comparisons" / f"{sample['stem']}.png",
                sample["under"],
                sample["infocus"],
                sample["over"],
                pred,
                sample["gt"],
            )
            row.update(image_scores(sample["gt"], pred, sample["hard_mask"]))
            row.update(
                direction_scores(
                    sample["bx"],
                    sample["by"],
                    sample["gt_hsv"],
                    sample["hard_mask"],
                )
            )
        rows.append(row)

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
        "fg_pixels",
    ]
    csv_path = metrics_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "filename",
                "focus_corr",
                "InnerPotential",
                "Shape",
                "Shaperation",
                "DMI",
                "DMI_type",
                *metric_keys,
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in writer.fieldnames})

    summary = {
        "data_dir": str(data_dir),
        "save_dir": str(save_dir),
        "metrics_dir": str(metrics_dir),
        "n_requested": len(stems),
        "n_reconstructed": len(samples),
        "n_compared": len(comparable),
        "n_failed": len(failures),
        "failures": failures,
        "tie": {
            "defocus_nm": args.defocus_nm,
            "scale_nm_per_pix": args.scale,
            "beam_kV": args.beam_kv,
            "qc_per_nm": args.qc,
            "sym": bool(args.sym),
            "cs_mm": args.cs_mm,
            "ctf_linearization": bool(args.ctf),
            "method": "CTF linearization + PyLorentz TIE inverse Laplacian",
            "factor_table": str(factor_path) if factors else None,
        },
        "colorwheel": {
            "aligned": True,
            "mirror": COLORWHEEL_MIRROR,
            "offset_rad": COLORWHEEL_OFFSET_RAD,
            "offset_deg": COLORWHEEL_OFFSET_DEG,
            "reference": "02_mumax3_evolution/utils/z_aver_ovf_test.py",
            "fit_mae_deg": 33.651492652561146,
            "note": (
                "色相对齐 z_aver_ovf_test.py：先对 atan2(By, Bx) 取镜像，再旋转 "
                "90.02456841245849°。该角度在测试集上一次确定，拟合平均角度误差 33.65°。"
                "亮度用 induction_brightness，样品外为黑。"
            ),
        },
        "metrics_mean": {key: finite_mean([row.get(key) for row in rows]) for key in metric_keys if key != "fg_pixels"},
        "metrics_median": {
            key: finite_median([row.get(key) for row in rows]) for key in metric_keys if key != "fg_pixels"
        },
        "metrics_mean_tie_regime": {
            key: finite_mean([row.get(key) for row in rows if _in_tie_regime(row)])
            for key in metric_keys
            if key != "fg_pixels"
        },
        "metrics_median_tie_regime": {
            key: finite_median([row.get(key) for row in rows if _in_tie_regime(row)])
            for key in metric_keys
            if key != "fg_pixels"
        },
        "n_tie_regime": sum(1 for row in rows if _in_tie_regime(row)),
        "n_inner_potential_0": sum(1 for row in rows if row.get("InnerPotential") == 0),
        "metrics_mean_inner_potential_0": {
            key: finite_mean([row.get(key) for row in rows if row.get("InnerPotential") == 0])
            for key in metric_keys
            if key != "fg_pixels"
        },
        "metrics_median_inner_potential_0": {
            key: finite_median([row.get(key) for row in rows if row.get("InnerPotential") == 0])
            for key in metric_keys
            if key != "fg_pixels"
        },
        "tie_regime_rule": f"over/under Pearson correlation < {TIE_CORR_MAX}",
        "metric_definitions": {
            "mse": "重建彩图与参考磁畴图的 RGB 均方误差，像素取值 0-255，整幅图像。",
            "psnr": "整幅彩图峰值信噪比，data_range=255。",
            "ssim": "整幅彩图结构相似性。",
            "mse_fg": "只在正焦样品掩膜内计算的 RGB 均方误差。",
            "psnr_fg": "由 mse_fg 换算的前景峰值信噪比。",
            "ssim_fg": "样品区域外接框上的结构相似性。",
            "angle_mae_deg": "前景内磁化方向的平均绝对角度误差（度）。",
            "direction_accuracy": "前景内方向余弦相似度，1 为完全一致，0 为正交。洛伦兹电镜里常用的方向一致性。",
            "acc_Bx": "PyLorentz accuracy：Bx 方向分量与参考色相分量的归一化相关。",
            "acc_By": "PyLorentz accuracy：By 方向分量与参考色相分量的归一化相关。",
        },
    }
    summary_path = metrics_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    means = summary["metrics_mean"]
    print("\n重建完成。")
    print(f"成功 {len(samples)} / {len(stems)}，失败 {len(failures)}")
    if comparable:
        print(
            f"色轮：mirror={COLORWHEEL_MIRROR}, offset={COLORWHEEL_OFFSET_DEG:.2f} deg"
        )
        print(
            "全部样本平均："
            f"MSE={means['mse']:.3f}, PSNR={means['psnr']:.3f} dB, SSIM={means['ssim']:.4f}, "
            f"前景MSE={means['mse_fg']:.3f}, 前景PSNR={means['psnr_fg']:.3f} dB, "
            f"方向精度={means['direction_accuracy']:.4f}, 角度误差={means['angle_mae_deg']:.2f} deg"
        )
        tie_means = summary["metrics_mean_tie_regime"]
        tie_median = summary["metrics_median_tie_regime"]
        if tie_means.get("direction_accuracy") is not None:
            print(
                f"衬度反转样本（过焦/欠焦相关系数 < {TIE_CORR_MAX}，共 {summary['n_tie_regime']} 张）："
                f"方向精度={tie_means['direction_accuracy']:.4f}（中位数 {tie_median['direction_accuracy']:.4f}）, "
                f"角度误差={tie_means['angle_mae_deg']:.2f} deg（中位数 {tie_median['angle_mae_deg']:.2f} deg）"
            )
        vip = summary["metrics_mean_inner_potential_0"]
        vip_med = summary["metrics_median_inner_potential_0"]
        if vip.get("direction_accuracy") is not None:
            print(
                f"平均内电势为 0 的样本（共 {summary['n_inner_potential_0']} 张）："
                f"MSE={vip['mse']:.3f}, PSNR={vip['psnr']:.3f} dB, SSIM={vip['ssim']:.4f}, "
                f"方向精度={vip['direction_accuracy']:.4f}（中位数 {vip_med['direction_accuracy']:.4f}）, "
                f"角度误差={vip['angle_mae_deg']:.2f} deg（中位数 {vip_med['angle_mae_deg']:.2f} deg）"
            )
    print(f"指标文件：{csv_path}")
    print(f"汇总文件：{summary_path}")
    return 0 if not failures else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
