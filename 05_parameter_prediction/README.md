# 05 磁参数预测

输入为过焦、欠焦和磁畴彩图，共 5 通道。当前任务是分类：

- `K_vector`：`(0, 0, 1)`、`(0, 1, 0)`、`(0, 1, 1)`
- `DMI type`：`Bulk`、`Surface`

论文主结果使用 AlexNet、ResNet50 和 U-Net。仓库同时保留 VGG 和 ViT 作为补充基线。

## 数据表

- `datasets_set/magnetic_params_norm.csv`
- `datasets_set/magnetic_params_raw.csv`
- `datasets_set/all_LLG_split.csv`

图像路径是相对路径。运行前设置：

```bat
set LTEM_DATA_ROOT=D:\path\to\dataset_root
```

## 训练

```bat
conda activate ltem-ml

cd AlexNet
python smoke_test.py
python train.py --name alexnet_cls --batch_size 16 --n_epochs 75 --n_epochs_decay 25 --lr 0.0002 --image_size 256 --gpu_ids 0
python evaluate.py --name alexnet_cls --epoch best --phase test --gpu_ids 0

cd ..\resnet50
python train.py --name resnet50_cls --batch_size 16 --n_epochs 75 --n_epochs_decay 25 --lr 0.0002 --image_size 256 --gpu_ids 0

cd ..\U-net
python train.py --name unet_cls --batch_size 16 --n_epochs 75 --n_epochs_decay 25 --lr 0.0002 --image_size 256 --gpu_ids 0
```

VGG 和 ViT 的命令相同，只需进入对应文件夹并改 `--name`。
