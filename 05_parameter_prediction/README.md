# 05 Magnetic-parameter prediction

The input consists of overfocus, underfocus, and color domain images, for a total of 5 channels. The current task is classification:

- `K_vector`: `(0, 0, 1)`, `(0, 1, 0)`, `(0, 1, 1)`
- `DMI type`: `Bulk`, `Surface`

The main paper results use AlexNet, ResNet50, and U-Net. VGG and ViT are retained as additional baselines.

## Data tables

- `datasets_set/magnetic_params_norm.csv`
- `datasets_set/magnetic_params_raw.csv`
- `datasets_set/all_LLG_split.csv`

Image paths are relative. Set the data root before running:

```bat
set LTEM_DATA_ROOT=D:\path\to\dataset_root
```

## Training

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

The VGG and ViT commands are the same. Enter the corresponding folder and change `--name`.
