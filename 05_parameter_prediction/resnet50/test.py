"""Subset inference: write predicted K_vector and DMI type, no images."""
import argparse
import csv
import os

import torch
from torch.utils.data import DataLoader

from dataset import (
    DEFAULT_PARAM_CSV,
    DMI_TYPE_CLASSES,
    K_VECTOR_CLASSES,
    MagParamClsDataset,
)
from models import build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--param_csv', type=str, default=DEFAULT_PARAM_CSV)
    p.add_argument('--name', type=str, default='resnet50_cls')
    p.add_argument('--checkpoints_dir', type=str, default='./checkpoints')
    p.add_argument('--results_dir', type=str, default='./results')
    p.add_argument('--phase', type=str, default='test')
    p.add_argument('--image_size', type=int, default=256)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--num_test', type=int, default=50)
    p.add_argument('--gpu_ids', type=str, default='0')
    p.add_argument('--epoch', type=str, default='best')
    return p.parse_args()


def main():
    opt = parse_args()
    device = torch.device('cpu')
    if opt.gpu_ids != '-1' and torch.cuda.is_available():
        device = torch.device(f'cuda:{opt.gpu_ids.split(",")[0]}')

    ckpt = os.path.join(opt.checkpoints_dir, opt.name, f'{opt.epoch}_net.pth')
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(ckpt)

    out_dir = os.path.join(opt.results_dir, opt.name, f'{opt.phase}_{opt.epoch}')
    os.makedirs(out_dir, exist_ok=True)

    ds = MagParamClsDataset(opt.param_csv, opt.phase, opt.image_size, opt.num_test)
    loader = DataLoader(ds, batch_size=opt.batch_size, shuffle=False)
    net = build_model(in_ch=5, n_k=3, n_dmi=2, image_size=opt.image_size).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device))
    net.eval()

    rows = []
    with torch.no_grad():
        for batch in loader:
            x = batch['X'].to(device)
            logit_k, logit_d = net(x)
            pred_k = logit_k.argmax(1).cpu()
            pred_d = logit_d.argmax(1).cpu()
            for j in range(x.size(0)):
                rows.append({
                    'id': batch['id'][j],
                    'dataset': batch['dataset'][j],
                    'K_vector_true': batch['k_name'][j],
                    'K_vector_pred': K_VECTOR_CLASSES[int(pred_k[j])],
                    'DMI_type_true': batch['dmi_name'][j],
                    'DMI_type_pred': DMI_TYPE_CLASSES[int(pred_d[j])],
                })
    csv_path = os.path.join(out_dir, 'predictions.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['id', 'dataset', 'K_vector_true', 'K_vector_pred', 'DMI_type_true', 'DMI_type_pred'],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {len(rows)} predictions to {csv_path}')


if __name__ == '__main__':
    main()
