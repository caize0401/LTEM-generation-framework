# 02 MuMax3 微磁演化

这一部分调用 MuMax3，完成从参数表到磁矩、相位和 0 V 图像的全流程。

## 脚本

| 文件 | 作用 |
|------|------|
| `generate_ltem.py` | 早期完整生成脚本，也可用来生成正交表 |
| `run_detailed.py` | 当前主流程，默认 `relax()` |
| `run_llg.py` | 同一套参数，改为 LLG 时间积分 1.2 ns |
| `run_irregular.py` | 不规则掩膜样品 |
| `install_test/` | MuMax3 安装冒烟测试 |

网格为 256×256×1，格子 2 nm。相位厚度 10 nm。成像条件为 200 kV、离焦 ±100 μm。

## 运行

```bat
conda activate ltem-sim
set MUMAX3_EXE=C:\path\to\mumax3.exe

python run_detailed.py --numbers 11111111111
python run_llg.py --numbers 11111111111
python run_irregular.py
```

`run_detailed.py` 和 `run_llg.py` 默认读取 `01_preprocessing/tables/factor_table_test_data.xlsx`。  
正式批量计算时请换成对应形状的完整参数表：

```bat
python run_detailed.py --table ..\01_preprocessing\tables\factor_table_2.xlsx
```

输出默认写到仓库的 `outputs/mumax3_evolution/`。

## 安装检查

```bat
cd install_test
run_smoke_test.bat
```
