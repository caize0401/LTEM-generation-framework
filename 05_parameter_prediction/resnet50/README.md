# ResNet50 classification

Input: overfocus + underfocus + color domain image  
Output: `K_vector` and `DMI type`

```bat
conda activate ltem-ml
python smoke_test.py
python train.py --name resnet50_cls --batch_size 16 --n_epochs 100 --lr 0.0002 --image_size 256 --gpu_ids 0
python evaluate.py --name resnet50_cls --epoch best --phase test --gpu_ids 0
```
