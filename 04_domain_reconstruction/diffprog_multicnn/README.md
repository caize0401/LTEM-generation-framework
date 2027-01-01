# DiffProg-MultiCNN

原论文：https://www.nature.com/articles/s41524-020-00485-2

原文用 CNN 从磁畴图像估计材料参数。本目录按其中的深层 CNN 特征提取思路，改成三通道离焦图像到磁畴彩图的重建。

```bat
conda activate ltem-ml
python smoke_test.py
python train.py --name cnn_ltem --batch_size 4 --n_epochs 100 --lr 0.0002 --image_size 256 --gpu_ids 0
python test.py --name cnn_ltem --epoch best --phase test --num_test 100 --gpu_ids 0
python evaluate.py --name cnn_ltem --epoch best --phase test --gpu_ids 0
```

默认读取 `../datasets_set/all_LLG_split.csv`。图像目录由 `LTEM_DATA_ROOT` 解析。
