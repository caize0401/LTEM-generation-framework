# SIPRAD-MultiInput

原论文：https://www.nature.com/articles/s41524-024-01285-8

本目录保留 SIPRAD 的 DIP / U-Net 生成网络，并改成有监督任务：

- 输入：in-focus + overfocus + underfocus
- 输出：domain 彩图

```bat
conda activate ltem-ml
python smoke_test.py
python train.py --name siprad_ltem --batch_size 4 --n_epochs 100 --lr 0.0002 --image_size 256 --gpu_ids 0
python test.py --name siprad_ltem --epoch best --phase test --num_test 100 --gpu_ids 0
python evaluate.py --name siprad_ltem --epoch best --phase test --gpu_ids 0
```

默认读取 `../datasets_set/all_LLG_split.csv`。图像目录由 `LTEM_DATA_ROOT` 解析。
