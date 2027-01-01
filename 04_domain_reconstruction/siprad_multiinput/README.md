# SIPRAD-MultiInput

Original paper: https://www.nature.com/articles/s41524-024-01285-8

This folder keeps the SIPRAD DIP / U-Net generator and converts the task to supervised reconstruction:

- Input: in-focus + overfocus + underfocus
- Output: color domain image

```bat
conda activate ltem-ml
python smoke_test.py
python train.py --name siprad_ltem --batch_size 4 --n_epochs 100 --lr 0.0002 --image_size 256 --gpu_ids 0
python test.py --name siprad_ltem --epoch best --phase test --num_test 100 --gpu_ids 0
python evaluate.py --name siprad_ltem --epoch best --phase test --gpu_ids 0
```

By default the code reads `../datasets_set/all_LLG_split.csv`. Image directories are resolved from `LTEM_DATA_ROOT`.
