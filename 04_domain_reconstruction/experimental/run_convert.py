# -*- coding: utf-8 -*-
"""把两套实验 LTEM 数据按样品整理，并用 PyLorentz 从离焦像重建磁畴彩图。

加速电压在原始文件里没有写出，相位的绝对标度按 200 kV 计算。
色相只由重建感应的方向决定，离焦符号未知时整幅方向可能反转。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import tifffile
from PIL import Image

PYLORENTZ_ROOT = Path(__file__).resolve().parent.parent / "pylorentz"
sys.path.insert(0, str(PYLORENTZ_ROOT))

from PyLorentz.dataset.defocused_dataset import DefocusedDataset
from PyLorentz.dataset.through_focal_series import ThroughFocalSeries
from PyLorentz.phase.sitie import SITIE
from PyLorentz.phase.tie import TIE
import reconstruct_domains

import ncempy.io as nio

SRC1 = Path(os.environ.get("LTEM_EXP_ROOT", str(Path(__file__).resolve().parents[2] / "data" / "experimental"))) / "zenodo_10901581_AI_enabled_Lorentz_microscopy"
SRC2 = Path(os.environ.get("LTEM_EXP_ROOT", str(Path(__file__).resolve().parents[2] / "data" / "experimental"))) / "zenodo_14503519_phase_retrieval_Lorentz_TEM"
ROOT = Path(__file__).resolve().parent
OUT1 = ROOT / "zenodo_10901581_AI_enabled_Lorentz_microscopy"
OUT2 = ROOT / "zenodo_14503519_phase_retrieval_Lorentz_TEM"

BEAM_V = 200e3
# 单张图没有离焦量。符号取负只影响感应方向的正反，不改变畴的形状。
SINGLE_DEFOCUS_NM = -1.0e5
QC_NM = 0.003


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def to_uint8(image: np.ndarray) -> np.ndarray:
    values = image.astype(np.float64)
    lo, hi = np.percentile(values, (0.5, 99.5))
    if not np.isfinite(lo) or hi <= lo:
        lo, hi = float(np.min(values)), float(np.max(values))
    if hi <= lo:
        hi = lo + 1.0
    scaled = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    return np.round(scaled * 255.0).astype(np.uint8)


def save_gray(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(image), mode="L").save(path)
    tifffile.imwrite(path.with_suffix(".tif"), image.astype(np.float32))


def save_rgb(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(path)


def read_dm(path: Path) -> tuple[np.ndarray, float]:
    reader = nio.dm.fileDM(str(path), verbose=False)
    reader.parseHeader()
    data = reader.getDataset(0)
    image = np.asarray(data["data"], dtype=np.float64)
    pixel = float(data["pixelSize"][0])
    unit = str(data["pixelUnit"][0])
    if unit == "µm":
        pixel *= 1000.0
    elif unit not in ("nm", "nanometer", "nanometers"):
        raise ValueError(f"{path.name} 的像素单位无法换算: {unit}")
    return image, pixel


def bin_image(image: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return image
    height, width = image.shape
    height = height - height % factor
    width = width - width % factor
    cropped = image[:height, :width]
    return cropped.reshape(height // factor, factor, width // factor, factor).mean(axis=(1, 3))


def render_domain(bx: np.ndarray, by: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return reconstruct_domains.render_domain(bx, by, mask)


def save_domain(sample_dir: Path, bx: np.ndarray, by: np.ndarray, phase: np.ndarray, mask: np.ndarray) -> None:
    domain = render_domain(bx, by, mask)
    save_rgb(sample_dir / "domain.png", domain)
    np.savez_compressed(
        sample_dir / "induction.npz",
        Bx=bx.astype(np.float32),
        By=by.astype(np.float32),
        phase_B=phase.astype(np.float32),
        mask=mask.astype(np.uint8),
    )


def reconstruct_sitie(image: np.ndarray, scale_nm: float, defocus_nm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dataset = DefocusedDataset(
        images=image,
        defvals=[defocus_nm],
        scale=scale_nm,
        beam_energy=BEAM_V,
        simulated=False,
        verbose=0,
    )
    dataset.preprocess(hotpix=True, fast=True)
    sitie = SITIE(dataset, sym=False, qc=QC_NM, verbose=0)
    sitie.reconstruct()
    return sitie.Bx, sitie.By, sitie.phase_B


def reconstruct_tie(
    under: np.ndarray,
    infocus: np.ndarray,
    over: np.ndarray,
    scale_nm: float,
    defocus_nm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stack = np.stack([under, infocus, over])
    series = ThroughFocalSeries(
        stack,
        scale=scale_nm,
        defvals=[-abs(defocus_nm), 0.0, abs(defocus_nm)],
        beam_energy=BEAM_V,
        use_mask=False,
        simulated=False,
        verbose=0,
    )
    series.preprocess(hotpix=True, fast=True)
    tie = TIE(series, sym=False, qc=QC_NM, verbose=0)
    tie.reconstruct(index=0, verbose=0)
    return tie.Bx, tie.By, tie.phase_B


def full_mask(shape: tuple[int, int]) -> np.ndarray:
    return np.ones(shape, dtype=bool)


def edge_mask(shape: tuple[int, int], margin: int) -> np.ndarray:
    mask = full_mask(shape)
    if margin <= 0:
        return mask
    mask[:margin, :] = False
    mask[-margin:, :] = False
    mask[:, :margin] = False
    mask[:, -margin:] = False
    return mask


def crop_valid(image: np.ndarray) -> np.ndarray:
    """去掉导出时补上的全黑边。这些黑边会在重建里变成一圈伪彩。"""
    positive = image[image > 0]
    if positive.size == 0:
        return image
    reference = float(np.median(positive))
    if reference <= 0:
        return image
    rows = np.flatnonzero(image.mean(axis=1) > 0.02 * reference)
    cols = np.flatnonzero(image.mean(axis=0) > 0.02 * reference)
    if rows.size == 0 or cols.size == 0:
        return image
    return image[int(rows[0]) : int(rows[-1]) + 1, int(cols[0]) : int(cols[-1]) + 1]


def wire_mask(infocus: np.ndarray) -> np.ndarray:
    """真空在视场中心，纳米线更暗，并且贴着图像边缘。"""
    height, width = infocus.shape
    background = float(np.median(infocus[height // 5 : 4 * height // 5, width // 5 : 4 * width // 5]))
    raw = infocus < 0.92 * background
    raw = ndi.binary_opening(raw, iterations=1)
    raw = ndi.binary_closing(raw, iterations=2)
    raw = ndi.binary_fill_holes(raw)
    labels, count = ndi.label(raw)
    if count == 0:
        return full_mask(infocus.shape)
    sizes = np.array(ndi.sum(np.ones_like(labels, dtype=np.float64), labels, index=np.arange(1, count + 1)))
    keep = np.flatnonzero(sizes >= 0.002 * raw.size) + 1
    if keep.size == 0:
        return full_mask(infocus.shape)
    return np.isin(labels, keep)


def flake_mask(image: np.ndarray) -> np.ndarray:
    """去掉明显不在样品上的暗边。样品内部的裂纹保留。"""
    smooth = ndi.gaussian_filter(image, 16)
    bright = float(np.percentile(smooth, 70))
    raw = smooth > 0.55 * bright
    raw = ndi.binary_opening(raw, iterations=2)
    raw = ndi.binary_fill_holes(raw)
    labels, count = ndi.label(raw)
    if count == 0:
        return full_mask(image.shape)
    sizes = np.array(ndi.sum(np.ones_like(labels, dtype=np.float64), labels, index=np.arange(1, count + 1)))
    mask = labels == int(np.argmax(sizes)) + 1
    if float(mask.mean()) < 0.4:
        return full_mask(image.shape)
    return mask


def convert_single(source: Path, sample_dir: Path, scale_nm: float | None, note: str) -> None:
    if source.suffix.lower() == ".dm4":
        image, scale = read_dm(source)
    else:
        image = crop_valid(tifffile.imread(source).astype(np.float64))
        scale = 1.0 if scale_nm is None else scale_nm
    input_dir = sample_dir / "input"
    save_gray(input_dir / "defocus.png", image)
    bx, by, phase = reconstruct_sitie(image, scale, SINGLE_DEFOCUS_NM)
    save_domain(sample_dir, bx, by, phase, edge_mask(image.shape, 40))
    write_json(
        sample_dir / "metadata.json",
        {
            "sample_id": sample_dir.name,
            "source_file": str(source),
            "input_case": "single_defocus",
            "method": "SITIE",
            "beam_energy_V": BEAM_V,
            "scale_nm_per_px": scale,
            "scale_is_assumed": scale_nm is None and source.suffix.lower() != ".dm4",
            "defocus_nm": SINGLE_DEFOCUS_NM,
            "defocus_is_assumed": True,
            "qc_per_nm": QC_NM,
            "note": note,
        },
    )
    print(f"[SITIE] {sample_dir.name}", flush=True)


def convert_trio(sample_dir: Path, under_path: Path, in_path: Path, over_path: Path, defocus_nm: float) -> None:
    under, scale = read_dm(under_path)
    infocus, scale_in = read_dm(in_path)
    over, scale_over = read_dm(over_path)
    if not (np.isclose(scale, scale_in) and np.isclose(scale, scale_over)):
        raise RuntimeError("三张图的像素尺寸不一致")
    input_dir = sample_dir / "input"
    save_gray(input_dir / "underfocus.png", under)
    save_gray(input_dir / "infocus.png", infocus)
    save_gray(input_dir / "overfocus.png", over)
    support = flake_mask(infocus) & edge_mask(under.shape, 40)
    bx_tie, by_tie, phase_tie = reconstruct_tie(under, infocus, over, scale, defocus_nm)
    tie_rgb = render_domain(bx_tie, by_tie, support)
    save_rgb(sample_dir / "domain_tie.png", tie_rgb)
    # ±700 μm 处欠焦和过焦的高频衬度并不反号，对称 TIE 会把斯格明子抵消掉。
    # 欠焦图本身有清晰的泡状衬度，改用单图 SITIE，离焦符号用文件里的欠焦。
    bx, by, phase = reconstruct_sitie(under, scale, -abs(defocus_nm))
    save_domain(sample_dir, bx, by, phase, support)
    write_json(
        sample_dir / "metadata.json",
        {
            "sample_id": sample_dir.name,
            "source_files": {
                "underfocus": str(under_path),
                "infocus": str(in_path),
                "overfocus": str(over_path),
            },
            "input_case": "under_in_over",
            "method": "SITIE_on_underfocus",
            "tie_also_saved": "domain_tie.png",
            "beam_energy_V": BEAM_V,
            "scale_nm_per_px": scale,
            "defocus_nm": -abs(defocus_nm),
            "defocus_is_assumed": False,
            "qc_per_nm": QC_NM,
            "note": (
                "三张图都在。对称 TIE 先算过，结果在 domain_tie.png。"
                "欠焦和过焦的高频相关为正，衬度没有反号，TIE 把泡状磁衬度抵消了。"
                "最终磁畴用欠焦单图 SITIE，离焦取文件中的 -0.7 mm。"
            ),
        },
    )
    print(f"[SITIE after TIE] {sample_dir.name}", flush=True)


def convert_onesided_nanowire(sample_dir: Path) -> None:
    """只用走向正焦的前半段。后半段是同一侧离焦折返，不当作过焦。"""
    files = {
        -668160.0: "001_unflip_12kX_4096_3.0s_-668160.0.dm4",
        -460800.0: "002_unflip_12kX_4096_3.0s_-460800.0.dm4",
        -345600.0: "003_unflip_12kX_4096_3.0s_-345600.0.dm4",
        -230400.0: "004_unflip_12kX_4096_3.0s_-230400.0.dm4",
        -207360.0: "005_unflip_12kX_4096_3.0s_-207360.0.dm4",
        -126720.0: "006_unflip_12kX_4096_3.0s_-126720.0.dm4",
        -109440.0: "007_unflip_12kX_4096_3.0s_-109440.0.dm4",
        -57600.0: "008_unflip_12kX_4096_3.0s_-57600.0.dm4",
        -28800.0: "009_unflip_12kX_4096_3.0s_-28800.0.dm4",
        -11520.0: "010_unflip_12kX_4096_3.0s_-11520.0.dm4",
        0.0: "011_unflip_12kX_4096_3.0s_0.0.dm4",
    }
    bin_factor = 4
    chosen_nm = -57600.0
    images = {}
    scale = None
    for defocus, name in files.items():
        image, pixel = read_dm(SRC2 / name)
        if scale is None:
            scale = pixel * bin_factor
        images[defocus] = bin_image(image, bin_factor)
    input_dir = sample_dir / "input"
    save_gray(input_dir / "infocus.png", images[0.0])
    save_gray(input_dir / "underfocus.png", images[chosen_nm])
    for defocus, image in images.items():
        save_gray(input_dir / "series" / f"df_{int(defocus):+d}nm.png", image)
    # 缺失的过焦侧用正焦对欠焦做线性外推，使输入满足 PyLorentz 的 ±离焦 TIE。
    under = images[chosen_nm]
    infocus = images[0.0]
    over = 2.0 * infocus - under
    save_gray(input_dir / "overfocus_extrapolated.png", over)
    bx, by, phase = reconstruct_tie(under, infocus, over, scale, abs(chosen_nm))
    mask = wire_mask(infocus)
    save_domain(sample_dir, bx, by, phase, mask)
    save_gray(sample_dir / "wire_mask.png", mask.astype(np.float64))
    write_json(
        sample_dir / "metadata.json",
        {
            "sample_id": sample_dir.name,
            "source_directory": str(SRC2),
            "input_case": "one_sided_through_focal",
            "method": "TIE_with_extrapolated_opposite_defocus",
            "beam_energy_V": BEAM_V,
            "scale_nm_per_px": scale,
            "bin_factor": bin_factor,
            "defocus_nm_used": chosen_nm,
            "defocus_is_assumed": False,
            "qc_per_nm": QC_NM,
            "series_defocus_nm": sorted(files),
            "note": (
                "001 到 011 是从 -668 μm 走到正焦。012 到 021 沿同一侧折返，没有用作过焦。"
                "重建使用 -57.6 μm 和正焦，缺失的正离焦由 2*正焦-欠焦 补上。"
                "图像在重建前做了 4 倍分箱。"
            ),
        },
    )
    print(f"[TIE one-sided] {sample_dir.name} mask_fraction={mask.mean():.3f}", flush=True)


def organize_holography(sample_dir: Path) -> None:
    hologram, scale = read_dm(SRC2 / "H2_48kx_70V_4s_0.019._0075.dm4")
    reference, _ = read_dm(SRC2 / "R2_48kx_70V_4s_0.019._0076.dm4")
    binned_h = bin_image(hologram, 4)
    binned_r = bin_image(reference, 4)
    save_gray(sample_dir / "input" / "hologram.png", binned_h)
    save_gray(sample_dir / "input" / "reference.png", binned_r)
    write_json(
        sample_dir / "metadata.json",
        {
            "sample_id": sample_dir.name,
            "input_case": "off_axis_holography",
            "method": None,
            "scale_nm_per_px_original": scale,
            "preview_bin_factor": 4,
            "note": "这是离轴全息，不是离焦洛伦兹像。本流程不做磁畴转换。预览图做了 4 倍分箱。",
        },
    )
    print(f"[skip] {sample_dir.name}", flush=True)


def organize_ptychography(sample_dir: Path) -> None:
    write_json(
        sample_dir / "metadata.json",
        {
            "sample_id": sample_dir.name,
            "source_file": str(SRC2 / "py4d_raw_float32_binned.hdf5"),
            "input_case": "lorentz_4d_stem",
            "method": None,
            "note": (
                "分箱后的四维衍射数据，扫描 150×150，衍射图 33×33。"
                "不是离焦照片，不能用 TIE 或 SITIE。未复制 hdf5。"
            ),
        },
    )
    print(f"[skip] {sample_dir.name}", flush=True)


def main() -> None:
    temperatures = [
        ("011_FC500_41K.tif", "FC500_41K", "41 K，500 Oe 场冷后的单张实验洛伦兹像。"),
        ("014_FC500_39K.tif", "FC500_39K", "39 K，500 Oe 场冷后的单张实验洛伦兹像。"),
        ("018_FC500_35K.tif", "FC500_35K", "35 K，500 Oe 场冷后的单张实验洛伦兹像。"),
        ("021_FC500_30K.tif", "FC500_30K", "30 K，500 Oe 场冷后的单张实验洛伦兹像。"),
        ("024_FC500_24K.tif", "FC500_24K", "24 K，500 Oe 场冷后的单张实验洛伦兹像。"),
    ]
    for filename, sample_id, note in temperatures:
        convert_single(
            SRC1 / filename,
            OUT1 / "samples" / sample_id,
            scale_nm=None,
            note=note + " tif 里没有像素尺寸，重建时按 1 nm/像素占位，只保留畴的方向图。",
        )
    convert_trio(
        OUT1 / "samples" / "CGT_210104_S1_T23K_B500",
        SRC1 / "029_CGT_210104_S1_Tx0.1_Ty0_x6000_B500_df-0.7mm_T23K_W2.dm4",
        SRC1 / "032_CGT_210104_S1_Tx0.1_Ty0_x6000_B500_df0mm_T23K_W2.dm4",
        SRC1 / "035_CGT_210104_S1_Tx0.1_Ty0_x6000_B500_df0.7mm_T23K_W2.dm4",
        defocus_nm=7.0e5,
    )
    convert_onesided_nanowire(OUT2 / "samples" / "NiFe_nanowire_TFS")
    organize_holography(OUT2 / "samples" / "NiFe_nanowire_holography")
    organize_ptychography(OUT2 / "samples" / "NiFe_nanowire_4DSTEM")
    print("done", flush=True)


if __name__ == "__main__":
    main()
