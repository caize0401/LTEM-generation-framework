# 数据目录

本仓库不附带大体量图像。请把已发布数据解压到这里，或设置 `LTEM_DATA_ROOT` / `LTEM_EXP_ROOT`。

推荐结构：

```text
data/
  simulated data/
    LLG_shape_1_1/
    LLG_shape_1_2/
    LLG_shape_2_1/
    LLG_shape_2_2/
    LLG_shape_3_x/
    relax_shape_1_1/
  experimental/
    zenodo_10901581_AI_enabled_Lorentz_microscopy/
    zenodo_14503519_phase_retrieval_Lorentz_TEM/
  test_data/
```

每个模拟子集通常包含 `data/`、`images/`、参数表和 metadata。  
训练脚本通过 CSV 中的相对路径 `simulated data/.../images` 查找图像。
