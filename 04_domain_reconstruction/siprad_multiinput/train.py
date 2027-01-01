"""Train SIPRAD-style DIP generator: (I,O,U) -> color."""
import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import DEFAULT_SPLIT_CSV, LTEMDomainDataset
from models import build_model
from train_utils import LossLogger, save_epoch_visuals


def parse_args():
    p = argparse.ArgumentParser(description='Train SIPRAD-adapted LTEM reconstructor')
    p.add_argument('--split_csv', type=str, default=DEFAULT_SPLIT_CSV)
    p.add_argument('--name', type=str, default='siprad_ltem')
    p.add_argument('--checkpoints_dir', type=str, default='./checkpoints')
    p.add_argument('--image_size', type=int, default=256)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--n_epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--lambda_L1', type=float, default=100.0)
    p.add_argument('--lambda_MSE', type=float, default=1.0)
    p.add_argument('--base', type=int, default=64)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--max_dataset_size', type=int, default=None)
    p.add_argument('--gpu_ids', type=str, default='0')
    p.add_argument('--print_freq', type=int, default=100)
    p.add_argument('--n_val_images', type=int, default=8, help='validation images saved each epoch')
    p.add_argument('--max_val_size', type=int, default=200, help='max val samples used for val L1')
    return p.parse_args()


def main():
    opt = parse_args()
    ckpt_dir = os.path.join(opt.checkpoints_dir, opt.name)
    web_dir = os.path.join(ckpt_dir, 'web')
    img_dir = os.path.join(web_dir, 'images')
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    device = torch.device('cpu')
    if opt.gpu_ids != '-1' and torch.cuda.is_available():
        device = torch.device(f'cuda:{opt.gpu_ids.split(",")[0]}')

    train_ds = LTEMDomainDataset(opt.split_csv, 'train', opt.image_size, opt.max_dataset_size)
    train_loader = DataLoader(train_ds, batch_size=opt.batch_size, shuffle=True,
                              num_workers=opt.num_workers, pin_memory=True)

    val_ds = LTEMDomainDataset(opt.split_csv, 'val', opt.image_size, opt.max_val_size)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    logger = LossLogger(os.path.join(ckpt_dir, 'loss_log.txt'))
    logger.log(f'Train samples: {len(train_ds)} | Val samples: {len(val_ds)} | device: {device}')
    logger.log(f'split_csv: {opt.split_csv}')
    logger.log(f'Options: {vars(opt)}')

    net = build_model(3, 3, opt.base, opt.depth).to(device)
    optim = torch.optim.Adam(net.parameters(), lr=opt.lr, betas=(0.5, 0.999))
    crit_l1 = nn.L1Loss()
    crit_mse = nn.MSELoss()

    net.train()
    global_step = 0
    best_val_l1 = float('inf')
    for epoch in range(1, opt.n_epochs + 1):
        t0 = time.time()
        epoch_loss = 0.0
        for batch in train_loader:
            a = batch['A'].to(device)
            b = batch['B'].to(device)
            fake = net(a)
            loss_l1 = crit_l1(fake, b)
            loss_mse = crit_mse(fake, b)
            loss = opt.lambda_L1 * loss_l1 + opt.lambda_MSE * loss_mse
            optim.zero_grad()
            loss.backward()
            optim.step()
            epoch_loss += loss.item()
            global_step += 1
            if global_step % opt.print_freq == 0:
                msg = (f'(epoch: {epoch}, iters: {global_step}, time: {time.time()-t0:.3f}) '
                       f'loss: {loss.item():.6f} L1: {loss_l1.item():.6f} MSE: {loss_mse.item():.6f}')
                logger.log(msg)

        avg = epoch_loss / max(1, len(train_loader))
        val_l1 = save_epoch_visuals(net, val_loader, device, img_dir, epoch, opt.n_val_images)
        logger.log(f'End of epoch {epoch}/{opt.n_epochs} | train_loss={avg:.6f} | '
                   f'val_L1={val_l1:.6f} | time={time.time()-t0:.1f}s')

        # Only keep latest + best (by validation L1)
        torch.save(net.state_dict(), os.path.join(ckpt_dir, 'latest_net_G.pth'))
        if val_l1 < best_val_l1:
            best_val_l1 = val_l1
            torch.save(net.state_dict(), os.path.join(ckpt_dir, 'best_net_G.pth'))
            logger.log(f'New best model saved: best_net_G.pth (val_L1={best_val_l1:.6f})')

    logger.log(f'Training done. best_val_L1={best_val_l1:.6f}')


if __name__ == '__main__':
    main()
