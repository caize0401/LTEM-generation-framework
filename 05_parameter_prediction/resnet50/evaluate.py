"""Evaluate classifier on a split and write per-sample CSV plus summary TXT."""
import argparse
import csv
import os
from datetime import datetime

import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader

from dataset import (
    DEFAULT_PARAM_CSV,
    DMI_TYPE_CLASSES,
    K_VECTOR_CLASSES,
    MagParamClsDataset,
)
from models import build_model


def parse_args():
    p = argparse.ArgumentParser(description='Evaluate ResNet50 magnetic-parameter classifier')
    p.add_argument('--param_csv', type=str, default=DEFAULT_PARAM_CSV)
    p.add_argument('--name', type=str, default='resnet50_cls')
    p.add_argument('--checkpoints_dir', type=str, default='./checkpoints')
    p.add_argument('--results_dir', type=str, default='./results')
    p.add_argument('--phase', type=str, default='test')
    p.add_argument('--epoch', type=str, default='best', help='best or latest')
    p.add_argument('--image_size', type=int, default=256)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--num_test', type=int, default=None, help='None = full split')
    p.add_argument('--gpu_ids', type=str, default='0')
    p.add_argument('--num_workers', type=int, default=4)
    return p.parse_args()


def main():
    opt = parse_args()
    device = torch.device('cpu')
    if opt.gpu_ids != '-1' and torch.cuda.is_available():
        device = torch.device(f'cuda:{opt.gpu_ids.split(",")[0]}')

    ckpt = os.path.join(opt.checkpoints_dir, opt.name, f'{opt.epoch}_net.pth')
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(ckpt)

    out_root = os.path.join(opt.results_dir, opt.name, f'{opt.phase}_{opt.epoch}_eval')
    os.makedirs(out_root, exist_ok=True)

    ds = MagParamClsDataset(opt.param_csv, opt.phase, opt.image_size, opt.num_test)
    loader = DataLoader(
        ds, batch_size=opt.batch_size, shuffle=False,
        num_workers=opt.num_workers, pin_memory=(device.type == 'cuda'),
    )
    n_total = len(ds)
    print(f'Evaluating {n_total} samples | ckpt={ckpt} | device={device}')

    net = build_model(in_ch=5, n_k=3, n_dmi=2, image_size=opt.image_size).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device))
    net.eval()

    rows = []
    k_true, k_pred = [], []
    d_true, d_pred = [], []
    k_correct = 0
    dmi_correct = 0
    both_correct = 0
    done = 0
    with torch.no_grad():
        for batch in loader:
            x = batch['X'].to(device)
            logit_k, logit_d = net(x)
            pred_k = logit_k.argmax(1).cpu()
            pred_d = logit_d.argmax(1).cpu()
            for j in range(x.size(0)):
                true_k = int(batch['k_label'][j])
                true_d = int(batch['dmi_label'][j])
                pk = int(pred_k[j])
                pdmi = int(pred_d[j])
                k_ok = int(pk == true_k)
                d_ok = int(pdmi == true_d)
                k_correct += k_ok
                dmi_correct += d_ok
                both_correct += int(k_ok and d_ok)
                k_true.append(true_k)
                k_pred.append(pk)
                d_true.append(true_d)
                d_pred.append(pdmi)
                rows.append({
                    'idx': done,
                    'id': batch['id'][j],
                    'dataset': batch['dataset'][j],
                    'K_vector_true': K_VECTOR_CLASSES[true_k],
                    'K_vector_pred': K_VECTOR_CLASSES[pk],
                    'DMI_type_true': DMI_TYPE_CLASSES[true_d],
                    'DMI_type_pred': DMI_TYPE_CLASSES[pdmi],
                    'K_correct': k_ok,
                    'DMI_correct': d_ok,
                })
                done += 1
            if done % 500 == 0 or done == n_total:
                print(f'[{done}/{n_total}]')

    csv_path = os.path.join(out_root, 'metrics_per_sample.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                'idx', 'id', 'dataset',
                'K_vector_true', 'K_vector_pred',
                'DMI_type_true', 'DMI_type_pred',
                'K_correct', 'DMI_correct',
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    k_acc = k_correct / max(1, n_total)
    dmi_acc = dmi_correct / max(1, n_total)
    both_acc = both_correct / max(1, n_total)
    mean_acc = 0.5 * (k_acc + dmi_acc)
    k_prec, k_rec, k_f1, _ = precision_recall_fscore_support(
        k_true, k_pred, labels=list(range(len(K_VECTOR_CLASSES))), average='macro', zero_division=0
    )
    d_prec, d_rec, d_f1, _ = precision_recall_fscore_support(
        d_true, d_pred, labels=list(range(len(DMI_TYPE_CLASSES))), average='macro', zero_division=0
    )
    k_prec_c, k_rec_c, k_f1_c, k_sup_c = precision_recall_fscore_support(
        k_true, k_pred, labels=list(range(len(K_VECTOR_CLASSES))), average=None, zero_division=0
    )
    d_prec_c, d_rec_c, d_f1_c, d_sup_c = precision_recall_fscore_support(
        d_true, d_pred, labels=list(range(len(DMI_TYPE_CLASSES))), average=None, zero_division=0
    )

    report_path = os.path.join(out_root, 'metrics_summary.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('ResNet50 Magnetic Parameter Classification Report\n')
        f.write('=' * 50 + '\n')
        f.write(f'time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
        f.write(f'model: {opt.name}\n')
        f.write(f'checkpoint: {ckpt}\n')
        f.write(f'param_csv: {opt.param_csv}\n')
        f.write(f'phase: {opt.phase}\n')
        f.write(f'n_samples: {n_total}\n')
        f.write(f'image_size: {opt.image_size}\n')
        f.write('-' * 50 + '\n')
        f.write(f'K_vector accuracy : {k_acc:.6f}\n')
        f.write(f'K_vector precision: {float(k_prec):.6f}  (macro)\n')
        f.write(f'K_vector recall   : {float(k_rec):.6f}  (macro)\n')
        f.write(f'K_vector F1       : {float(k_f1):.6f}  (macro)\n')
        f.write(f'DMI type accuracy : {dmi_acc:.6f}\n')
        f.write(f'DMI type precision: {float(d_prec):.6f}  (macro)\n')
        f.write(f'DMI type recall   : {float(d_rec):.6f}  (macro)\n')
        f.write(f'DMI type F1       : {float(d_f1):.6f}  (macro)\n')
        f.write(f'Mean accuracy     : {mean_acc:.6f}\n')
        f.write(f'Both correct      : {both_acc:.6f}\n')
        f.write('-' * 50 + '\n')
        f.write('K_vector per class:\n')
        for i, name in enumerate(K_VECTOR_CLASSES):
            f.write(
                f'  {name}: precision={k_prec_c[i]:.6f} recall={k_rec_c[i]:.6f} '
                f'F1={k_f1_c[i]:.6f} support={int(k_sup_c[i])}\n'
            )
        f.write('DMI type per class:\n')
        for i, name in enumerate(DMI_TYPE_CLASSES):
            f.write(
                f'  {name}: precision={d_prec_c[i]:.6f} recall={d_rec_c[i]:.6f} '
                f'F1={d_f1_c[i]:.6f} support={int(d_sup_c[i])}\n'
            )
        f.write('-' * 50 + '\n')
        f.write(f'csv: {csv_path}\n')
        f.write('Notes: input is overfocus + underfocus + domain; labels from standardized table.\n')
        f.write('Macro precision / recall / F1 are unweighted means over classes.\n')

    print('=' * 50)
    print(f'K_vector accuracy : {k_acc:.6f}')
    print(f'K_vector precision: {float(k_prec):.6f}')
    print(f'K_vector recall   : {float(k_rec):.6f}')
    print(f'K_vector F1       : {float(k_f1):.6f}')
    print(f'DMI type accuracy : {dmi_acc:.6f}')
    print(f'DMI type precision: {float(d_prec):.6f}')
    print(f'DMI type recall   : {float(d_rec):.6f}')
    print(f'DMI type F1       : {float(d_f1):.6f}')
    print(f'Mean accuracy     : {mean_acc:.6f}')
    print(f'Both correct      : {both_acc:.6f}')
    print(f'CSV: {csv_path}')
    print(f'Report: {report_path}')


if __name__ == '__main__':
    main()
