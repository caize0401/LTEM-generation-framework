# AlexNet 分类

输入：过焦 + 欠焦 + 磁畴彩图  
输出：`K_vector` 和 `DMI type`

```bat
conda activate ltem-ml
python smoke_test.py
python train.py --name alexnet_cls --batch_size 16 --n_epochs 100 --lr 0.0002 --image_size 256 --gpu_ids 0
python evaluate.py --name alexnet_cls --epoch best --phase test --gpu_ids 0
```
