# -*- coding: utf-8 -*-
"""从磁参数表生成 LTEM 模拟图像。

流程与实验记录一致：

1. 按材料参数的水平做完全析因（正交）表，11 位 Number 与
   ``datasets/factor_table_2.xlsx`` 的编码一致。
2. 每一行写一个 mx3，用 Mumax3 从随机磁矩自由弛豫到稳态，保存 OVF。
3. 读出磁矩，z 向平均，xy 用磁矩为 0 的真空补到 256×256。
4. 用 Mansuripur 傅里叶变换由 M 得到矢量势的 z 分量积分 Az，
   再得到电子相位 φ = π Az / φ0，并加上平均内电势的静电相位。
5. 200 kV、离焦 ±100 μm、相干照明下的衬度传递函数成像。
   强度按现有离焦图的灰阶拉伸：背景约 125，标准差约 22。
6. 磁畴彩图色轮与 datasets/test_data/magnetization 同向：屏幕上顺时针为
   绿、黄、红、粉、紫、蓝。色相 (atan2(-My, Mx)+π)/(2π)，饱和度 1，
   亮度随 |Mz| 下降。正焦图是样品轮廓（样品白、真空黑）。

调用示例见同目录 ``运行说明.txt``，或执行 ``python generate_ltem.py -h``。
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.constants as physcon
from matplotlib.colors import hsv_to_rgb
from openpyxl import Workbook, load_workbook
from PIL import Image
from PyLorentz.utils.microscopes import Microscope

# 与 datasets/factor_table_2.xlsx 中 116640 行完全析因表一致的水平。
# Number 为 11 位：第 8、9 位固定为 1，其余位按下表从 1 起编号。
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
    "9": 1000000,
}
KVEC_LEVELS = {
    "1": "(0, 0, 1)",
    "2": "(0, 1, 0)",
    "3": "(0, 1, 1)",
}
A_LEVELS = {"1": 5e-12, "2": 1e-11, "3": 2e-11}
DMI_LEVELS = {"1": 0.0, "2": 0.0005, "3": 0.001, "4": 0.002, "5": 0.005}
SHAPE_LEVELS = {"1": "Rectangle", "2": "Cylinder"}
RATIO_LEVELS = {"1": "1:1", "2": "3:2", "3": "3:1"}
V0_LEVELS = {"1": 0, "2": 10, "3": 20, "4": 30}
DMITYPE_LEVELS = {"1": "Bulk", "2": "Surface"}

# 现有 256×256 图像里，样品长边占 151 像素，短边按比例取整后与掩膜外接框一致。
RATIO_SHAPE = {
    "1:1": (151, 151),  # (ny, nx)，y 为图像行、长边
    "3:2": (151, 101),
    "3:1": (151, 51),
}

COLUMNS = [
    "Number",
    "Ms",
    "K",
    "K_vector",
    "A",
    "DMI",
    "Shape",
    "Shaperation",
    "alpha",
    "InnerPotential",
    "DMI type",
]

PHI0_GAUSS_NM2 = physcon.h / (2.0 * physcon.e) * 1e22
def _default_mumax() -> Path:
    env = os.environ.get("MUMAX3_EXE", "").strip()
    if env:
        return Path(env)
    found = shutil.which("mumax3") or shutil.which("mumax3.exe")
    if found:
        return Path(found)
    local = Path(r"F:\Software\mumax3\mumax3.exe")
    if local.is_file():
        return local
    return Path("mumax3")


MUMAX_DEFAULT = _default_mumax()
TABLE_DEFAULT = Path(__file__).resolve().parent.parent / "01_preprocessing" / "tables" / "factor_table_test_data.xlsx"
OUT_DEFAULT = Path(__file__).resolve().parent.parent / "outputs" / "generate_ltem"
# 已有离焦图的灰阶：背景约 125，整幅标准差约 22。弱磁相位做对数和不做几乎一样，
# 强静电势再取对数会把直方图拉离这组图，所以这里用线性拉伸。
DISPLAY_BACKGROUND = 125.0
DISPLAY_STD = 22.0
# 色轮方向与 datasets/test_data/magnetization 一致：顺时针绿黄红粉紫蓝。
# z_aver_ovf_test.py 用 atan2(My, Mx)，画出来是逆时针，这里把 My 取反。
# 已有迷宫彩图样品内的中位亮度约 0.3。
# 垂直分量居中（亮度中位数落在下面这个区间）时用伽马对齐；两端保持公式本身。
COLOR_VALUE_TARGET = 0.30
COLOR_GAMMA_LO = 0.30
COLOR_GAMMA_HI = 0.80
COLOR_GAMMA_CAP = 4.5


def interaction_constant(beam_v: float = 200e3) -> float:
    """电子与静电势的相互作用常数，单位 1/(V·nm)。"""
    epsilon = 0.5 * physcon.e / physcon.m_e / physcon.c**2
    lam = (
        physcon.h
        * 1.0e9
        / np.sqrt(2.0 * physcon.m_e * physcon.e)
        / np.sqrt(beam_v + epsilon * beam_v**2)
    )
    gamma = 1.0 + physcon.e * beam_v / physcon.m_e / physcon.c**2
    return 2.0 * np.pi * physcon.m_e * gamma * physcon.e * lam * 1.0e-18 / physcon.h**2


def ms_to_gauss(ms_apm: float) -> float:
    """饱和磁化强度 (A/m) 换成磁感应强度 μ0·Ms，单位 Gauss。"""
    return float(ms_apm) * physcon.mu_0 * 1.0e4


def encode_number(
    ms: float,
    k: float,
    k_vector: str,
    a_ex: float,
    dmi: float,
    shape: str,
    ratio: str,
    inner_potential: float,
    dmi_type: str,
) -> str:
    """把一行参数编成 11 位 Number。"""

    def digit(levels: dict, value, name: str) -> str:
        for key, level in levels.items():
            if isinstance(level, float):
                if np.isclose(level, float(value), rtol=0, atol=1e-15):
                    return key
            elif str(level) == str(value):
                return key
        raise KeyError(f"{name} 不在正交表水平内: {value}")

    chars = ["1"] * 11
    chars[0] = digit(MS_LEVELS, ms, "Ms")
    chars[1] = digit(K_LEVELS, k, "K")
    chars[2] = digit(KVEC_LEVELS, k_vector, "K_vector")
    chars[3] = digit(A_LEVELS, a_ex, "A")
    chars[4] = digit(DMI_LEVELS, dmi, "DMI")
    chars[5] = digit(SHAPE_LEVELS, shape, "Shape")
    chars[6] = digit(RATIO_LEVELS, ratio, "Shaperation")
    chars[9] = digit(V0_LEVELS, inner_potential, "InnerPotential")
    chars[10] = digit(DMITYPE_LEVELS, dmi_type, "DMI type")
    return "".join(chars)


def decode_number(number: str) -> dict:
    """按 11 位 Number 还原参数。第 8、9 位必须是 1。"""
    text = str(number).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if len(text) != 11 or not text.isdigit():
        raise ValueError(f"Number 必须是 11 位数字: {number}")
    if text[7] != "1" or text[8] != "1":
        raise ValueError(f"Number 第 8、9 位应为 1: {text}")
    return {
        "Number": text,
        "Ms": MS_LEVELS[text[0]],
        "K": K_LEVELS[text[1]],
        "K_vector": KVEC_LEVELS[text[2]],
        "A": A_LEVELS[text[3]],
        "DMI": DMI_LEVELS[text[4]],
        "Shape": SHAPE_LEVELS[text[5]],
        "Shaperation": RATIO_LEVELS[text[6]],
        "alpha": 1,
        "InnerPotential": V0_LEVELS[text[9]],
        "DMI type": DMITYPE_LEVELS[text[10]],
    }


def write_orthogonal_table(path: Path) -> int:
    """写出全部水平的完全析因表。行数 = 各因子水平数之积（116640）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook(write_only=True)
    ws = wb.create_sheet("factors")
    ws.append(COLUMNS)
    count = 0
    for ms_d, ms in MS_LEVELS.items():
        for k_d, k in K_LEVELS.items():
            for kv_d, kv in KVEC_LEVELS.items():
                for a_d, a_ex in A_LEVELS.items():
                    for d_d, dmi in DMI_LEVELS.items():
                        for s_d, shape in SHAPE_LEVELS.items():
                            for r_d, ratio in RATIO_LEVELS.items():
                                for v_d, v0 in V0_LEVELS.items():
                                    for t_d, dmi_type in DMITYPE_LEVELS.items():
                                        number = (
                                            f"{ms_d}{k_d}{kv_d}{a_d}{d_d}{s_d}{r_d}11{v_d}{t_d}"
                                        )
                                        ws.append(
                                            [
                                                number,
                                                ms,
                                                k,
                                                kv,
                                                a_ex,
                                                dmi,
                                                shape,
                                                ratio,
                                                1,
                                                v0,
                                                dmi_type,
                                            ]
                                        )
                                        count += 1
    wb.save(path)
    return count


def load_table(path: Path) -> list[dict]:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    rows = ws.iter_rows(values_only=True)
    header = [str(c).strip() if c is not None else "" for c in next(rows)]
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        raise ValueError(f"参数表缺少列 {missing}: {path}")
    index = {name: header.index(name) for name in COLUMNS}
    records = []
    for row in rows:
        if row[index["Number"]] is None:
            continue
        number = str(row[index["Number"]]).strip()
        if number.endswith(".0"):
            number = number[:-2]
        record = {name: row[index[name]] for name in COLUMNS}
        record["Number"] = number
        records.append(record)
    wb.close()
    return records


def parse_vector(text: str) -> tuple[float, float, float]:
    parts = str(text).replace("(", "").replace(")", "").split(",")
    if len(parts) != 3:
        raise ValueError(f"无法解析晶轴方向: {text}")
    return tuple(float(p) for p in parts)


def shape_cells(ratio: str) -> tuple[int, int]:
    key = str(ratio).strip()
    if key not in RATIO_SHAPE:
        raise ValueError(f"未知形状比例: {ratio}")
    return RATIO_SHAPE[key]


def write_mx3(
    record: dict,
    path: Path,
    cell_nm: float,
    nz: int,
    thickness_nm: float,
    grid: int,
    seed: int | None = None,
) -> None:
    """写 Mumax3 脚本：随机初态，自由弛豫到稳态，保存磁矩。

    计算网格面内取 2 的幂。样品平移半个格子，使 151、101、51 这些奇数边长
    正好落在整数个单元格上。用 relax() 做无进动的自由弛豫；minimize() 在
    256 网格上会停在力矩几乎为零、但能量更高的垂直磁化鞍点上。
    """
    ny, nx = shape_cells(record["Shaperation"])
    if nx > grid or ny > grid:
        raise ValueError(f"样品 {nx}×{ny} 超过计算网格 {grid}")
    cell_m = cell_nm * 1e-9
    # z 向必须和面内用同一个格子。这一版 Mumax 在 z 格子不同时，
    # 会把相邻层弛豫成大小相等、方向相反的磁矩，平均后样品像是没有磁矩。
    z_cell_m = cell_m
    lx = nx * cell_m
    ly = ny * cell_m
    shift = -0.5 * cell_m
    ux, uy, uz = parse_vector(record["K_vector"])
    dmi_type = str(record["DMI type"]).strip().lower()
    dmi = float(record["DMI"])
    if dmi_type == "bulk":
        dmi_line = f"Dbulk = {dmi:.8g}\nDind = 0"
    elif dmi_type == "surface":
        dmi_line = f"Dind = {dmi:.8g}\nDbulk = 0"
    else:
        raise ValueError(f"未知 DMI 类型: {record['DMI type']}")
    shape = str(record["Shape"]).strip().lower()
    if shape == "rectangle":
        shape_expr = f"Rect({lx:.8g}, {ly:.8g})"
    elif shape == "cylinder":
        shape_expr = f"Ellipse({lx:.8g}, {ly:.8g})"
    else:
        raise ValueError(f"未知形状: {record['Shape']}")
    if seed is None:
        seed = int(record["Number"]) % (2**31 - 1)
        if seed == 0:
            seed = 1
    else:
        seed = int(seed)
    script = f"""// LTEM {record['Number']}
SetGridsize({grid}, {grid}, {nz})
SetCellsize({cell_m:.8g}, {cell_m:.8g}, {z_cell_m:.8g})
Msat = {float(record['Ms']):.8g}
Aex = {float(record['A']):.8g}
Ku1 = {float(record['K']):.8g}
AnisU = vector({ux:.8g}, {uy:.8g}, {uz:.8g})
alpha = {float(record['alpha']):.8g}
{dmi_line}
SetGeom({shape_expr}.transl({shift:.8g}, {shift:.8g}, 0))
m = RandomMagSeed({seed})
RelaxTorqueThreshold = 1e-2
relax()
tableadd(MaxTorque)
tablesave()
save(m)
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="ascii")


def run_mumax(mumax: Path, mx3: Path, out_dir: Path, timeout: float) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "mumax_console.txt"
    cmd = [str(mumax), "-f", "-gpu", "0", "-o", str(out_dir), str(mx3)]
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=str(mumax.parent),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)
            raise TimeoutError(f"Mumax3 超过 {timeout:.0f} 秒仍未结束，已终止。日志：{log_path}")
    if code != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"Mumax3 失败，退出码 {code}\n{tail}")
    ovfs = sorted(out_dir.glob("m*.ovf"))
    if not ovfs:
        raise FileNotFoundError(f"未找到 OVF: {out_dir}")
    return ovfs[-1]


def read_magnetization(ovf_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """返回 z 向平均后的 mx, my, mz（形状 ny×nx）以及面内像素尺寸 nm。

    PyLorentz 读入顺序是 (mz, my, mx)，轴为 (3, z, y, x)。
    """
    from PyLorentz.io import read_ovf

    mags, scale, _zscale = read_ovf(str(ovf_path), mode="norm", v=0)
    mx = mags[2].mean(axis=0)
    my = mags[1].mean(axis=0)
    mz = mags[0].mean(axis=0)
    return mx, my, mz, float(scale)


def crop_to_sample(
    mx: np.ndarray, my: np.ndarray, mz: np.ndarray, threshold: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """裁到磁矩非零的外接矩形，去掉计算网格里多出来的真空。"""
    magnitude = np.sqrt(mx * mx + my * my + mz * mz)
    ys, xs = np.where(magnitude > threshold)
    if ys.size == 0:
        raise RuntimeError("弛豫结果里没有磁矩")
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return mx[y0:y1, x0:x1], my[y0:y1, x0:x1], mz[y0:y1, x0:x1]


def pad_to_canvas(arr: np.ndarray, canvas: int) -> np.ndarray:
    """真空补零。上、右各补 pad//2，左、下补剩余，与现有数据集掩膜对齐。"""
    ny, nx = arr.shape[-2:]
    if ny > canvas or nx > canvas:
        raise ValueError(f"磁矩尺寸 {(ny, nx)} 超过画布 {canvas}")
    pad_y = canvas - ny
    pad_x = canvas - nx
    top = pad_y // 2
    bottom = pad_y - top
    right = pad_x // 2
    left = pad_x - right
    widths = [(0, 0)] * (arr.ndim - 2) + [(top, bottom), (left, right)]
    return np.pad(arr, widths, mode="constant", constant_values=0)


def mansuripur_az(
    mx: np.ndarray,
    my: np.ndarray,
    b0_gauss: float,
    thickness_nm: float,
    scale_nm: float,
    fft_pad: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """由面内磁矩计算 Az 的路径积分和磁相位。

    mx、my 是 z 向平均、已按厚度归一到无量纲的磁矩。
    傅里叶变换与 PyLorentz 的 Mansuripur 公式一致：

        φ = ifft[ i (kx My - ky Mx) / k^2 ] · π B0 scale / φ0
        Az = ∫ A_z dz ，且 φ = π Az / φ0

    计算前把阵列再补一圈零，减弱周期边界对样品内部相位的影响，最后裁回原尺寸。
    """
    ny, nx = mx.shape
    if fft_pad:
        pad_y = int(np.ceil(ny / 2.0))
        pad_x = int(np.ceil(nx / 2.0))
    else:
        pad_y = 0
        pad_x = 0
    mx_t = np.pad(mx, ((pad_y, pad_y), (pad_x, pad_x))) * thickness_nm
    my_t = np.pad(my, ((pad_y, pad_y), (pad_x, pad_x))) * thickness_nm
    ky = np.fft.fftfreq(my_t.shape[0]) * 2.0 * np.pi
    kx = np.fft.fftfreq(my_t.shape[1]) * 2.0 * np.pi
    kx_grid, ky_grid = np.meshgrid(kx, ky)
    kk = np.sqrt(kx_grid**2 + ky_grid**2)
    zeros = kk == 0
    kk = kk.copy()
    kk[zeros] = 1.0
    sx = kx_grid / kk
    sy = ky_grid / kk
    sx[zeros] = 0.0
    sy[zeros] = 0.0
    prod = sx * np.fft.fft2(my_t) - sy * np.fft.fft2(mx_t)
    f_geom = (1j / kk) * prod
    f_geom[zeros] = 0.0
    geom = np.fft.ifft2(f_geom).real
    geom = geom[pad_y : pad_y + ny, pad_x : pad_x + nx]
    az = geom * b0_gauss * scale_nm
    phase = az * (np.pi / PHI0_GAUSS_NM2)
    return az, phase


def electrostatic_phase(
    support: np.ndarray,
    inner_potential_v: float,
    thickness_nm: float,
    beam_v: float,
) -> np.ndarray:
    """平均内电势引起的相位，单位 rad。常数项对强度没有影响，这里减去平均值。"""
    phase = interaction_constant(beam_v) * float(inner_potential_v) * thickness_nm * support
    return phase - phase.mean()


def contrast_uint8(
    image: np.ndarray,
    background: float = DISPLAY_BACKGROUND,
    target_std: float = DISPLAY_STD,
) -> np.ndarray:
    """把强度拉到和现有离焦图相近的灰阶：中位数为背景，标准差约 22。"""
    values = image.astype(np.float64)
    center = float(np.median(values))
    scale = float(values.std())
    if not np.isfinite(scale) or scale < 1e-15:
        return np.full(values.shape, np.uint8(round(background)), dtype=np.uint8)
    scaled = (values - center) / scale * target_std + background
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def color_magnetization(
    mx: np.ndarray,
    my: np.ndarray,
    mz: np.ndarray,
    support: np.ndarray,
) -> np.ndarray:
    """磁矩着色。屏幕上顺时针为绿、黄、红、粉、紫、蓝，与 test_data 磁畴一致。

    色相 = (atan2(-My, Mx) + π) / (2π)。相对 z_aver_ovf_test.py 只把 My 取反，
    饱和度和亮度公式不变。饱和度在有磁矩处为 1，亮度 = 1 - |Mz|。
    零矢量保持黑色。垂直分量中等的迷宫畴，再用伽马把样品内中位亮度收到约 0.3，
    和现有彩图的明暗接近；均匀面内磁畴亮度仍是 1。
    """
    angle = np.arctan2(-my, mx)
    hue = np.mod(angle + np.pi, 2.0 * np.pi) / (2.0 * np.pi)
    base = np.clip(1.0 - np.abs(mz), 0.0, 1.0)
    magnitude = np.hypot(np.hypot(mx, my), mz)
    inside = support & np.isfinite(magnitude) & (magnitude > 1e-6)
    value = np.zeros(hue.shape, dtype=np.float64)
    if np.any(inside):
        median = float(np.median(base[inside]))
        gamma = 1.0
        if COLOR_GAMMA_LO < median < COLOR_GAMMA_HI:
            gamma = float(np.log(COLOR_VALUE_TARGET) / np.log(median))
            gamma = float(np.clip(gamma, 1.0, COLOR_GAMMA_CAP))
        value[inside] = base[inside] ** gamma
    saturation = np.where(inside, 1.0, 0.0)
    rgb = np.array(hsv_to_rgb(np.stack([hue, saturation, value], axis=-1)), copy=True)
    rgb[~inside] = 0.0
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def save_gray(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="L").save(path)


def save_rgb(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(path)


def propagate_defocus(
    phase: np.ndarray,
    scale_nm: float,
    defocus_nm: float,
    beam_v: float,
    cs_nm: float,
    cc_nm: float,
    theta_c: float,
    def_spr_nm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """相干（或给定会聚角）下传播到 ±离焦，返回欠焦、过焦强度。"""
    wave = np.exp(1j * np.asarray(phase))
    scope = Microscope(
        E=beam_v,
        Cs=cs_nm,
        Cc=cc_nm,
        theta_c=theta_c,
        def_spr=def_spr_nm,
        scale=scale_nm,
    )
    padded = (wave.shape[0] * 2, wave.shape[1] * 2)
    scope.defocus = -abs(defocus_nm)
    under = scope.compute_image(wave, padded_shape=padded)
    scope.defocus = abs(defocus_nm)
    over = scope.compute_image(wave, padded_shape=padded)
    return under, over


def simulate_images(
    mx: np.ndarray,
    my: np.ndarray,
    mz: np.ndarray,
    support: np.ndarray,
    b0_gauss: float,
    inner_potential_v: float,
    thickness_nm: float,
    scale_nm: float,
    defocus_nm: float,
    beam_v: float,
    cs_nm: float,
    cc_nm: float,
    theta_c: float,
    def_spr_nm: float,
) -> dict[str, np.ndarray]:
    az, phase_b = mansuripur_az(mx, my, b0_gauss, thickness_nm, scale_nm)
    phase_e = electrostatic_phase(support, inner_potential_v, thickness_nm, beam_v)
    phase = phase_b + phase_e
    under, over = propagate_defocus(
        phase, scale_nm, defocus_nm, beam_v, cs_nm, cc_nm, theta_c, def_spr_nm
    )
    return {
        "mx": mx,
        "my": my,
        "mz": mz,
        "support": support.astype(np.uint8),
        "Az": az,
        "phase_B": phase_b,
        "phase_E": phase_e,
        "phase": phase,
        "underfocus": contrast_uint8(under),
        "overfocus": contrast_uint8(over),
        "infocus": np.where(support, np.uint8(255), np.uint8(0)),
        "magnetization": color_magnetization(mx, my, mz, support),
    }


def check_phase_matches_pylorentz() -> None:
    """用一块已知磁矩核对自写 Mansuripur 相位与 PyLorentz 一致。"""
    import sys
    import types

    if "numba" not in sys.modules:
        try:
            import numba  # noqa: F401
        except ModuleNotFoundError:
            # 磁相位只走 Mansuripur，不需要 numba；线性叠加那一支才会用到它。
            fake = types.ModuleType("numba")

            def jit(fn=None, **_kwargs):
                if fn is None or not callable(fn):

                    def deco(func):
                        return func

                    return deco
                return fn

            fake.jit = jit
            fake.prange = range
            sys.modules["numba"] = fake
    from PyLorentz.sim import SimLTEM

    ny, nx, nz = 48, 64, 3
    zscale = 2.0
    scale = 2.0
    thickness = nz * zscale
    yy, xx = np.mgrid[0:ny, 0:nx]
    support = (xx > 12) & (xx < 52) & (yy > 8) & (yy < 40)
    mx2 = np.zeros((ny, nx))
    my2 = support.astype(np.float64)
    mz2 = np.zeros((ny, nx))
    mags = np.zeros((3, nz, ny, nx))
    mags[0] = mz2
    mags[1] = my2
    mags[2] = mx2
    b0 = 500.0
    sim = SimLTEM(mags, scale=scale, zscale=zscale, verbose=0)
    sim.B0 = b0
    sim.sample_V0 = 0.0
    sim.compute_phase(method="mansuripur", tilt_x=0.0, tilt_y=0.0, beam_energy=200e3)
    _az, phase = mansuripur_az(mx2, my2, b0, thickness, scale, fft_pad=False)
    ref = sim.phase_B
    err = float(np.max(np.abs((phase - phase.mean()) - (ref - ref.mean()))))
    if err > 1e-6:
        raise RuntimeError(f"磁相位与 PyLorentz 不一致，最大偏差 {err:.3e} rad")
    print(f"相位核对通过，与 PyLorentz Mansuripur 的最大偏差 {err:.3e} rad")


def check_table_encoding(records: list[dict]) -> None:
    """确认表中的 Number 能还原出同一行参数。"""
    for record in records:
        decoded = decode_number(record["Number"])
        for key in ("Ms", "K", "A", "DMI", "InnerPotential"):
            if not np.isclose(float(decoded[key]), float(record[key]), rtol=0, atol=1e-12):
                raise ValueError(f"{record['Number']} 的 {key} 与编号编码不一致")
        for key in ("K_vector", "Shape", "Shaperation", "DMI type"):
            if str(decoded[key]) != str(record[key]).strip():
                raise ValueError(f"{record['Number']} 的 {key} 与编号编码不一致")
    print(f"参数编号核对通过，共 {len(records)} 行")


def mask_iou(predicted: np.ndarray, dataset_root: Path, number: str) -> float | None:
    reference = dataset_root / "infocus" / f"{number}.png"
    if not reference.is_file():
        return None
    other = np.array(Image.open(reference).convert("L")) > 128
    pred = predicted.astype(bool)
    if pred.shape != other.shape:
        return None
    union = np.logical_or(pred, other).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, other).sum() / union)


def process_record(record: dict, args: argparse.Namespace) -> None:
    number = record["Number"]
    sample_dir = args.out / "samples" / number
    sample_dir.mkdir(parents=True, exist_ok=True)
    mx3 = sample_dir / f"{number}.mx3"
    ovf_dir = sample_dir / "mumax"
    cell_nm = args.cell_nm
    thickness = args.thickness_nm
    write_mx3(record, mx3, cell_nm, args.nz, thickness, args.grid)
    print(f"[{number}] 运行 Mumax3 弛豫 ...", flush=True)
    ovf = run_mumax(args.mumax, mx3, ovf_dir, args.timeout)
    mx, my, mz, scale = read_magnetization(ovf)
    if not np.isclose(scale, cell_nm, rtol=0, atol=1e-3):
        print(f"[{number}] OVF 像素 {scale:.4g} nm，改用该值计算相位", flush=True)
        cell_nm = scale
    mx, my, mz = crop_to_sample(mx, my, mz)
    expected = shape_cells(str(record["Shaperation"]))
    if mx.shape != expected:
        print(f"[{number}] 样品像素 {mx.shape}，参数表对应 {expected}", flush=True)
    mx = pad_to_canvas(mx, args.canvas)
    my = pad_to_canvas(my, args.canvas)
    mz = pad_to_canvas(mz, args.canvas)
    support = np.hypot(np.hypot(mx, my), mz) > 0.5
    images = simulate_images(
        mx,
        my,
        mz,
        support,
        b0_gauss=ms_to_gauss(float(record["Ms"])),
        inner_potential_v=float(record["InnerPotential"]),
        thickness_nm=thickness,
        scale_nm=cell_nm,
        defocus_nm=args.defocus_um * 1e3,
        beam_v=args.beam_kv * 1e3,
        cs_nm=args.cs_mm * 1e6,
        cc_nm=args.cc_mm * 1e6,
        theta_c=args.theta_mrad * 1e-3,
        def_spr_nm=args.defocus_spread_nm,
    )
    for kind in ("infocus", "underfocus", "overfocus"):
        save_gray(args.out / kind / f"{number}.png", images[kind])
        save_gray(sample_dir / f"{kind}.png", images[kind])
    save_rgb(args.out / "magnetization" / f"{number}.png", images["magnetization"])
    save_rgb(sample_dir / "magnetization.png", images["magnetization"])
    np.savez_compressed(
        sample_dir / "fields.npz",
        mx=images["mx"],
        my=images["my"],
        mz=images["mz"],
        Az=images["Az"],
        phase_B=images["phase_B"],
        phase_E=images["phase_E"],
        phase=images["phase"],
        support=images["support"],
    )
    iou = mask_iou(images["support"], args.dataset, number)
    extra = f"，与已有正焦掩膜 IoU {iou:.4f}" if iou is not None else ""
    print(
        f"[{number}] 完成。相位范围 "
        f"[{images['phase'].min():.4f}, {images['phase'].max():.4f}] rad{extra}",
        flush=True,
    )


def microscope_kwargs(args: argparse.Namespace) -> dict:
    return {
        "scale_nm": args.cell_nm,
        "defocus_nm": args.defocus_um * 1e3,
        "beam_v": args.beam_kv * 1e3,
        "cs_nm": args.cs_mm * 1e6,
        "cc_nm": args.cc_mm * 1e6,
        "theta_c": args.theta_mrad * 1e-3,
        "def_spr_nm": args.defocus_spread_nm,
    }


def rerender_saved(args: argparse.Namespace) -> int:
    """用已经弛豫好的 fields.npz 重画四张图，不再跑 Mumax3，也不改原目录。"""
    source = args.reuse_samples
    paths = sorted(source.glob("*/fields.npz"))
    if args.numbers:
        wanted = {str(n).strip() for n in args.numbers}
        paths = [p for p in paths if p.parent.name in wanted]
        missing = wanted - {p.parent.name for p in paths}
        if missing:
            raise KeyError(f"这些编号没有 fields.npz: {sorted(missing)}")
    if not paths:
        raise FileNotFoundError(f"{source} 下没有 fields.npz")
    scope = microscope_kwargs(args)
    print(
        f"从 {source} 重画 {len(paths)} 个样品的离焦图和磁畴图，"
        f"离焦 ±{args.defocus_um:g} μm，会聚角 {args.theta_mrad:g} mrad。",
        flush=True,
    )
    for path in paths:
        number = path.parent.name
        saved = np.load(path)
        support = saved["support"].astype(bool)
        under, over = propagate_defocus(saved["phase"], **scope)
        images = {
            "infocus": np.where(support, np.uint8(255), np.uint8(0)),
            "underfocus": contrast_uint8(under),
            "overfocus": contrast_uint8(over),
            "magnetization": color_magnetization(saved["mx"], saved["my"], saved["mz"], support),
        }
        for kind in ("infocus", "underfocus", "overfocus"):
            save_gray(args.out / kind / f"{number}.png", images[kind])
        save_rgb(args.out / "magnetization" / f"{number}.png", images["magnetization"])
        print(f"[{number}] 已重画", flush=True)
    return len(paths)


def select_records(records: list[dict], numbers: list[str] | None, limit: int | None) -> list[dict]:
    if numbers:
        wanted = {str(n).strip() for n in numbers}
        found = [r for r in records if r["Number"] in wanted]
        missing = wanted - {r["Number"] for r in found}
        if missing:
            raise KeyError(f"参数表中没有这些编号: {sorted(missing)}")
        records = found
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError("没有需要计算的行")
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="由磁参数表批量生成 LTEM 模拟图像")
    parser.add_argument("--table", type=Path, default=TABLE_DEFAULT, help="参数表 xlsx")
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT, help="输出目录")
    parser.add_argument("--mumax", type=Path, default=MUMAX_DEFAULT, help="mumax3.exe")
    parser.add_argument("--dataset", type=Path, default=TABLE_DEFAULT.parent / "test_data", help="用于对照掩膜的数据集目录")
    parser.add_argument("--numbers", nargs="*", default=None, help="只算这些 Number")
    parser.add_argument("--limit", type=int, default=None, help="只算表中前 N 行")
    parser.add_argument("--make-table", type=Path, default=None, help="另存完整正交参数表后退出")
    parser.add_argument("--cell-nm", type=float, default=2.0, help="面内网格边长，纳米")
    parser.add_argument("--grid", type=int, default=256, help="Mumax 计算网格边长，取 2 的幂")
    parser.add_argument("--nz", type=int, default=1, help="厚度方向层数。默认 1 层，相位里另用样品厚度")
    parser.add_argument("--thickness-nm", type=float, default=10.0, help="写入相位的样品厚度，纳米")
    parser.add_argument("--canvas", type=int, default=256, help="补真空后的图像边长")
    parser.add_argument("--beam-kv", type=float, default=200.0, help="加速电压，kV")
    parser.add_argument("--defocus-um", type=float, default=100.0, help="离焦量绝对值，微米")
    parser.add_argument("--cs-mm", type=float, default=1.0, help="球差系数，毫米")
    parser.add_argument("--cc-mm", type=float, default=5.0, help="色差系数，毫米")
    parser.add_argument(
        "--theta-mrad",
        type=float,
        default=0.0,
        help="照明会聚角，毫弧度。0.6 mrad 在 ±100 μm 会抹掉迷宫衬度，默认用相干照明",
    )
    parser.add_argument("--defocus-spread-nm", type=float, default=120.0, help="离焦扩展，纳米")
    parser.add_argument("--timeout", type=float, default=900.0, help="单个样品的 Mumax3 超时，秒")
    parser.add_argument(
        "--reuse-samples",
        type=Path,
        default=None,
        help="已有 fields.npz 所在的 samples 目录。给定后只重画图像，不跑 Mumax3",
    )
    parser.add_argument("--skip-phase-check", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.make_table is not None:
        count = write_orthogonal_table(args.make_table)
        print(f"已写入正交参数表 {args.make_table} ，共 {count} 行")
        return 0
    if args.reuse_samples is not None:
        count = rerender_saved(args)
        print(f"全部完成，共 {count} 组。图像在 {args.out}")
        return 0
    mumax_path = Path(args.mumax)
    if not mumax_path.is_file():
        found = shutil.which(str(mumax_path))
        if found:
            args.mumax = Path(found)
        else:
            print(f"找不到 Mumax3: {args.mumax}", file=sys.stderr)
            print("请设置环境变量 MUMAX3_EXE，或把 mumax3 加入 PATH。", file=sys.stderr)
            return 1
    if not args.skip_phase_check:
        check_phase_matches_pylorentz()
    records = load_table(args.table)
    check_table_encoding(records)
    chosen = select_records(records, args.numbers, args.limit)
    print(
        f"将计算 {len(chosen)} 个样品。计算网格 {args.grid}×{args.grid}×{args.nz}，"
        f"格子 {args.cell_nm:g} nm，相位厚度 {args.thickness_nm:g} nm，输出画布 {args.canvas}。",
        flush=True,
    )
    for record in chosen:
        process_record(record, args)
    print(f"全部完成。图像在 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
