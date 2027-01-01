# DiffProg-MultiCNN

Original paper: https://www.nature.com/articles/s41524-020-00485-2

The original work uses a CNN to estimate material parameters from domain images. This folder follows the deep CNN feature-extraction design and adapts it to reconstruct a color domain image from three-channel defocused images.

```bat
conda activate ltem-ml
python smoke_test.py
python train.py --name cnn_ltem --batch_size 4 --n_epochs 100 --lr 0.0002 --image_size 256 --gpu_ids 0
python test.py --name cnn_ltem --epoch best --phase test --num_test 100 --gpu_ids 0
python evaluate.py --name cnn_ltem --epoch best --phase test --gpu_ids 0
```

By default the code reads `../datasets_set/all_LLG_split.csv`. Image directories are resolved from `LTEM_DATA_ROOT`.
