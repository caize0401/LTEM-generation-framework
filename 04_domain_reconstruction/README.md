# 04 Domain reconstruction

The common task is to recover a color domain image from defocused images. Three methods are compared:

| Folder | Method |
|--------|--------|
| `pylorentz` | Physics baseline: CTF linearization + TIE / SITIE |
| `siprad_multiinput` | Supervised three-channel reconstruction adapted from the SIPRAD paper |
| `diffprog_multicnn` | Three-channel reconstruction adapted from the DiffProg / CNN paper |
| `experimental` | Domain reconstruction on two public experimental datasets |

The inputs are in-focus, overfocus, and underfocus images. The output is a color domain image.

## PyLorentz

```bat
conda activate ltem-sim
python pylorentz\evaluate_pylorentz.py --name pylorentz_tie --phase test
```

Experimental-data reconstruction:

```bat
set LTEM_EXP_ROOT=D:\path\to\experimental_datasets
python experimental\run_convert.py
```

## Deep-learning models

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

The split file is `datasets_set/all_LLG_split.csv`. Image paths are relative, so set `LTEM_DATA_ROOT` before running.
