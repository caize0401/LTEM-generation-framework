# 03 不同平均内电势成像

平均内电势不参与微磁演化。本目录在已经保存的 0 V 磁相位和样品掩膜上，叠加 5、10、15、20、25、30 V 的静电相位，再重新传播得到欠焦和过焦图像。磁畴图和正焦图直接沿用 0 V 结果。

## 脚本

| 文件 | 对应数据 |
|------|----------|
| `render_innerpotential_images.py` | `LLG_shape_1_1` |
| `render_shape_2_1_images.py` | `LLG_shape_2_1` |
| `render_shape_3to2_images.py` | `LLG_shape_1_2` 与 `LLG_shape_2_2` |
| `render_shape_3_x_images.py` | `LLG_shape_3_x` |
| `build_relax_select.py` | 从弛豫结果中筛选收敛样品，并生成 7 档内电势图像 |

## 运行前

把对应子集放到 `LTEM_DATA_ROOT/simulated data/`，并保证每个样品目录中已有：

- `phase/phase_components.npz`
- `magnetization/plane_magnetization.npz`
- `images/domain.png`
- `images/infocus.png`

## 运行

```bat
conda activate ltem-sim
python render_innerpotential_images.py
python render_shape_2_1_images.py
python render_shape_3to2_images.py LLG_shape_1_2
python render_shape_3to2_images.py LLG_shape_2_2
python render_shape_3_x_images.py
python build_relax_select.py
```
