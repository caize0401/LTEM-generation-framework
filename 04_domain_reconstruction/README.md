# 04 磁畴重建

统一任务是：由离焦图像恢复磁畴彩图。比较三种方法：

| 文件夹 | 方法 |
|--------|------|
| `pylorentz` | 物理基线，CTF 线性化 + TIE / SITIE |
| `siprad_multiinput` | 按 SIPRAD 论文改成的三通道有监督重建 |
| `diffprog_multicnn` | 按 DiffProg / CNN 论文改成的三通道重建 |
| `experimental` | 两套公开实验数据的磁畴重建 |

输入为 in-focus、overfocus、underfocus，输出为 domain 彩图。

## PyLorentz

```bat
conda activate ltem-sim
python pylorentz\evaluate_pylorentz.py --name pylorentz_tie --phase test
```

实验数据重建：

```bat
set LTEM_EXP_ROOT=D:\path\to\experimental_datasets
python experimental\run_convert.py
```

## 深度学习模型

```bat
conda activate ltem-ml
set LTEM_DATA_ROOT=D:\path\to\dataset_root

cd siprad_multiinput
python smoke_test.py
python train.py --name siprad_ltem --batch_size 4 --n_epochs 100 --lr 0.0002 --image_size 256 --gpu_ids 0
python evaluate.py --name siprad_ltem --epoch best --phase test --gpu_ids 0

cd ..\diffprog_multicnn
python smoke_test.py
python train.py --name cnn_ltem --batch_size 4 --n_epochs 100 --lr 0.0002 --image_size 256 --gpu_ids 0
python evaluate.py --name cnn_ltem --epoch best --phase test --gpu_ids 0
```

划分文件在 `datasets_set/all_LLG_split.csv`。图像路径是相对路径，运行前请设置 `LTEM_DATA_ROOT`。
