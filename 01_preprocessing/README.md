# 01 数据预处理

这一部分准备磁参数表、样品几何和后续训练划分。

## 内容

- `tables/`：正交参数表、测试表和编号规则
- `geometry/`：不规则样品掩膜，以及 Mumax3 `imageShape` 所需的翻转/反色图
- `splits/`：按样品组划分 train/val/test，并生成磁参数标准化表

## 编号规则

11 位 `Number` 编码 Ms、K、K 方向、A、DMI、形状、长宽比、平均内电势和 DMI 类型。  
详细对照见：

- `tables/factor_table_2_编号规则.txt`
- `tables/编号说明.txt`

平均内电势不进入 MuMax3 演化。同一磁参数和几何只做一次微磁计算。

## 几何

规则样品包括矩形和椭圆，长宽比为 1:1、3:2、3:1。  
不规则样品使用闭合二值掩膜，并分成曲线轮廓、折线轮廓和混合轮廓。  
掩膜处理说明见 `geometry/掩膜几何说明.txt`。

## 生成完整正交表

```bat
conda activate ltem-sim
python ..\02_mumax3_evolution\generate_ltem.py --make-table tables\factor_table_orthogonal.xlsx
```

## 重新生成训练划分

先把模拟图像放到 `LTEM_DATA_ROOT/simulated data/`，再运行：

```bat
conda activate ltem-sim
python splits\make_splits.py
python splits\make_param_tables.py
```

划分单位是同一磁参数组，而不是单张图。只在第 10 位内电势不同的编号保持在同一 split。
