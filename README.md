# LTEM generation framework

这是多模态洛伦兹透射电镜（LTEM）数据集的生成与验证代码。流程从磁参数和样品几何出发，经 MuMax3 微磁演化、电子相位和多离焦成像，再用于磁畴重建和磁参数预测。

完整模拟数据集包含 17,472 组微磁结果和 489,216 张图像。本仓库只放代码、参数表、几何掩膜和训练划分索引，不包含大体量图像和权重。

## 目录

| 文件夹 | 内容 |
|--------|------|
| `01_preprocessing` | 参数编码、正交表、几何掩膜、训练/验证/测试划分 |
| `02_mumax3_evolution` | MuMax3 弛豫与 LLG 全流程，以及不规则样品模拟 |
| `03_mean_inner_potential` | 在已有 0 V 磁矩上生成 5–30 V 平均内电势图像 |
| `04_domain_reconstruction` | PyLorentz、SIPRAD-MultiInput、DiffProg-MultiCNN，以及实验数据重建 |
| `05_parameter_prediction` | AlexNet、ResNet50、U-Net，以及 VGG、ViT 分类基线 |

## 环境

模拟与重建使用 `environment.txt` 和 `requirements.txt`。  
深度学习训练使用 `requirements-ml.txt`。

```bat
conda create -n ltem-sim python=3.11
conda activate ltem-sim
pip install -r requirements.txt
pip install git+https://github.com/PyLorentz/PyLorentz.git

conda create -n ltem-ml python=3.8
conda activate ltem-ml
pip install -r requirements-ml.txt
```

MuMax3 需要单独安装，并满足 CUDA 可用。可通过下面任一方式指定：

```bat
set MUMAX3_EXE=C:\path\to\mumax3.exe
```

或把 `mumax3` 加入 PATH。

数据根目录默认是本仓库下的 `data/`。如果数据放在别处：

```bat
set LTEM_DATA_ROOT=D:\path\to\dataset_root
set LTEM_EXP_ROOT=D:\path\to\experimental_datasets
```

`LTEM_DATA_ROOT` 下应包含 `simulated data/LLG_shape_*`。  
`LTEM_EXP_ROOT` 下应包含两套 Zenodo 实验数据文件夹。

## 推荐运行顺序

1. 阅读 `01_preprocessing`，确认参数表和几何。
2. 用 `02_mumax3_evolution` 生成 0 V 微磁结果和基础图像。
3. 用 `03_mean_inner_potential` 补齐其他平均内电势图像。
4. 用 `04_domain_reconstruction` 做磁畴重建验证。
5. 用 `05_parameter_prediction` 做磁参数分类验证。

各步骤的具体命令见对应文件夹中的 README。

## 数据与代码的关系

- 模拟图像、OVF 和参数表的发布版本在 ScienceDB。
- 实验重建使用两套公开数据：
  - Zenodo 10.5281/zenodo.10901581
  - Zenodo 10.5281/zenodo.14503519
- PyLorentz 是外部依赖，请按官方仓库安装，不要把其源码再复制进本仓库。

## 引用

如果使用本代码或由其生成的数据，请同时引用本数据集论文，以及 MuMax3 和 PyLorentz。
