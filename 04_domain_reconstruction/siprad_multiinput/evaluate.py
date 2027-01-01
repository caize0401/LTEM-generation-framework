"""
Inference + metrics on test set with best/latest weights.
Saves predicted color maps, per-sample CSV, and average TXT report.
"""
import argparse
import csv
import os
from datetime import datetime

import numpy as np
import torch
from PIL import Image
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader

from dataset import DEFAULT_SPLIT_CSV, LTEMDomainDataset
from models import build_model


def parse_args():
    p = argparse.ArgumentParser(description='Evaluate SIPRAD LTEM reconstructor')
    p.add_argument('--split_csv', type=str, default=DEFAULT_SPLIT_CSV)
    p.add_argument('--name', type=str, default='siprad_ltem')
    p.add_argument('--checkpoints_dir', type=str, default='./checkpoints')
    p.add_argument('--results_dir', type=str, default='./results')
    p.add_argument('--phase', type=str, default='test')
    p.add_argument('--epoch', type=str, default='best', help='best or latest')
    p.add_argument('--image_size', type=int, default=256)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--num_test', type=int, default=None, help='None = full test set')
    p.add_argument('--base', type=int, default=64)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--gpu_ids', type=str, default='0')
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--save_real', action='store_true', help='also save GT color maps')
    return p.parse_args()


def denorm_to_u8(t):
    """[-1,1] tensor [B,3,H,W] -> uint8 numpy [B,H,W,3]"""
    arr = ((t.clamp(-1, 1) + 1) * 0.5).mul(255.0).byte().cpu().numpy()
    return np.transpose(arr, (0, 2, 3, 1))


def save_rgb(path, rgb_u8):
    Image.fromarray(rgb_u8).save(path, compress_level=1)


def compute_metrics(pred_u8, gt_u8):
    pred = pred_u8.astype(np.float64) / 255.0
    gt = gt_u8.astype(np.float64) / 255.0
    mse = mean_squared_error(gt, pred)
    mae = float(np.mean(np.abs(gt - pred)))
    psnr = 99.0 if mse == 0 else peak_signal_noise_ratio(gt, pred, data_range=1.0)
    ssim = structural_similarity(gt, pred, channel_axis=-1, data_range=1.0)
    return float(mse), float(mae), float(psnr), float(ssim)


def main():
    opt = parse_args()
    device = torch.device('cpu')
    if opt.gpu_ids != '-1' and torch.cuda.is_available():
        device = torch.device(f'cuda:{opt.gpu_ids.split(",")[0]}')

    ckpt = os.path.join(opt.checkpoints_dir, opt.name, f'{opt.epoch}_net_G.pth')
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(ckpt)

    out_root = os.path.join(opt.results_dir, opt.name, f'{opt.phase}_{opt.epoch}_eval')
    pred_dir = os.path.join(out_root, 'pred_color')
    real_dir = os.path.join(out_root, 'real_color')
    os.makedirs(pred_dir, exist_ok=True)
    if opt.save_real:
        os.makedirs(real_dir, exist_ok=True)

    ds = LTEMDomainDataset(opt.split_csv, opt.phase, opt.image_size, opt.num_test)
    loader = DataLoader(ds, batch_size=opt.batch_size, shuffle=False,
                        num_workers=opt.num_workers, pin_memory=(device.type == 'cuda'))
    n_total = len(ds)
    print(f'Evaluating {n_total} samples | ckpt={ckpt} | device={device} | batch={opt.batch_size}')

    net = build_model(3, 3, opt.base, opt.depth).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device))
    net.eval()

    rows = []
    mse_list, mae_list, psnr_list, ssim_list = [], [], [], []
    done = 0

    with torch.no_grad():
        for batch in loader:
            a = batch['A'].to(device, non_blocking=True)
            b = batch['B'].to(device, non_blocking=True)
            fake = net(a)
            pred_batch = denorm_to_u8(fake)
            gt_batch = denorm_to_u8(b)

            for j in range(a.size(0)):
                stem = batch['id'][j]
                pred_u8 = pred_batch[j]
                gt_u8 = gt_batch[j]
                mse, mae, psnr, ssim = compute_metrics(pred_u8, gt_u8)
                mse_list.append(mse)
                mae_list.append(mae)
                psnr_list.append(psnr)
                ssim_list.append(ssim)
                rows.append({
                    'idx': done,
                    'id': stem,
                    'dataset': batch['dataset'][j],
                    'path': batch['path'][j],
                    'MSE': f'{mse:.8f}',
                    'MAE': f'{mae:.8f}',
                    'PSNR': f'{psnr:.6f}',
                    'SSIM': f'{ssim:.6f}',
                })
                save_rgb(os.path.join(pred_dir, f'{stem}_fake_B.png'), pred_u8)
                if opt.save_real:
                    save_rgb(os.path.join(real_dir, f'{stem}_real_B.png'), gt_u8)
                done += 1

            if done % 500 == 0 or done == n_total:
                print(f'[{done}/{n_total}] last MSE={mse:.6f} MAE={mae:.6f} PSNR={psnr:.3f} SSIM={ssim:.4f}')

    csv_path = os.path.join(out_root, 'metrics_per_sample.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f, fieldnames=['idx', 'id', 'dataset', 'path', 'MSE', 'MAE', 'PSNR', 'SSIM']
        )
        writer.writeheader()
        writer.writerows(rows)

    avg_mse = float(np.mean(mse_list))
    avg_mae = float(np.mean(mae_list))
    avg_psnr = float(np.mean(psnr_list))
    avg_ssim = float(np.mean(ssim_list))
    std_mse = float(np.std(mse_list))
    std_mae = float(np.std(mae_list))
    std_psnr = float(np.std(psnr_list))
    std_ssim = float(np.std(ssim_list))

    report_path = os.path.join(out_root, 'metrics_summary.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('SIPRAD LTEM Evaluation Report\n')
        f.write('=' * 50 + '\n')
        f.write(f'time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
        f.write(f'model: {opt.name}\n')
        f.write(f'checkpoint: {ckpt}\n')
        f.write(f'split_csv: {opt.split_csv}\n')
        f.write(f'phase: {opt.phase}\n')
        f.write(f'n_samples: {n_total}\n')
        f.write(f'image_size: {opt.image_size}\n')
        f.write('-' * 50 + '\n')
        f.write(f'Average MSE : {avg_mse:.8f}  (std {std_mse:.8f})\n')
        f.write(f'Average MAE : {avg_mae:.8f}  (std {std_mae:.8f})\n')
        f.write(f'Average PSNR: {avg_psnr:.6f} dB  (std {std_psnr:.6f})\n')
        f.write(f'Average SSIM: {avg_ssim:.6f}  (std {std_ssim:.6f})\n')
        f.write('-' * 50 + '\n')
        f.write(f'pred images: {pred_dir}\n')
        f.write(f'csv: {csv_path}\n')
        f.write('Notes: metrics on denormalized RGB in [0,1] vs GT color.\n')

    print('=' * 50)
    print(f'Average MSE : {avg_mse:.8f}')
    print(f'Average MAE : {avg_mae:.8f}')
    print(f'Average PSNR: {avg_psnr:.6f} dB')
    print(f'Average SSIM: {avg_ssim:.6f}')
    print(f'CSV: {csv_path}')
    print(f'Report: {report_path}')
    print(f'Predictions: {pred_dir}')


if __name__ == '__main__':
    main()
