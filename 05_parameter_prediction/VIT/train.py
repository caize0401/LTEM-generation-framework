"""Train magnetic-parameter classifier: (O, U, domain) -> K_vector & DMI type."""
import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import DEFAULT_PARAM_CSV, MagParamClsDataset
from models import build_model
from train_utils import LossLogger


def parse_args():
    p = argparse.ArgumentParser(description='Train ViT magnetic-parameter classifier')
    p.add_argument('--param_csv', type=str, default=DEFAULT_PARAM_CSV)
    p.add_argument('--name', type=str, default='vit_cls')
    p.add_argument('--checkpoints_dir', type=str, default='./checkpoints')
    p.add_argument('--image_size', type=int, default=256)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--n_epochs', type=int, default=75, help='学习率保持不变的 epoch 数')
    p.add_argument('--n_epochs_decay', type=int, default=25, help='随后线性降到 0 的 epoch 数')
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--max_dataset_size', type=int, default=None)
    p.add_argument('--max_val_size', type=int, default=None, help='None = full val split')
    p.add_argument('--gpu_ids', type=str, default='0')
    p.add_argument('--print_freq', type=int, default=100)
    return p.parse_args()


@torch.no_grad()
def evaluate_loader(net, loader, device, crit, logger=None, print_freq=20):
    net.eval()
    loss_sum = 0.0
    n = 0
    k_correct = 0
    dmi_correct = 0
    total_steps = len(loader)
    t0 = time.time()
    for step, batch in enumerate(loader, 1):
        x = batch['X'].to(device, non_blocking=True)
        yk = batch['k_label'].to(device, non_blocking=True)
        yd = batch['dmi_label'].to(device, non_blocking=True)
        logit_k, logit_d = net(x)
        loss = crit(logit_k, yk) + crit(logit_d, yd)
        bs = x.size(0)
        loss_sum += loss.item() * bs
        n += bs
        k_correct += (logit_k.argmax(1) == yk).sum().item()
        dmi_correct += (logit_d.argmax(1) == yd).sum().item()
        if logger is not None and (step % print_freq == 0 or step == total_steps):
            logger.log(
                f'val step {step}/{total_steps} | seen={n} | '
                f'loss={loss_sum / max(1, n):.6f} | time={time.time() - t0:.1f}s'
            )
    net.train()
    n = max(1, n)
    k_acc = k_correct / n
    dmi_acc = dmi_correct / n
    return loss_sum / n, k_acc, dmi_acc, 0.5 * (k_acc + dmi_acc)


def main():
    opt = parse_args()
    ckpt_dir = os.path.join(opt.checkpoints_dir, opt.name)
    os.makedirs(ckpt_dir, exist_ok=True)

    device = torch.device('cpu')
    if opt.gpu_ids != '-1' and torch.cuda.is_available():
        device = torch.device(f'cuda:{opt.gpu_ids.split(",")[0]}')
        torch.backends.cudnn.benchmark = True

    train_ds = MagParamClsDataset(opt.param_csv, 'train', opt.image_size, opt.max_dataset_size)
    worker_kwargs = {}
    if opt.num_workers > 0:
        worker_kwargs = {'persistent_workers': True, 'prefetch_factor': 2}
    train_loader = DataLoader(
        train_ds, batch_size=opt.batch_size, shuffle=True,
        num_workers=opt.num_workers, pin_memory=True, **worker_kwargs,
    )
    val_ds = MagParamClsDataset(opt.param_csv, 'val', opt.image_size, opt.max_val_size)
    val_loader = DataLoader(
        val_ds, batch_size=opt.batch_size, shuffle=False,
        num_workers=opt.num_workers, pin_memory=True, **worker_kwargs,
    )

    logger = LossLogger(os.path.join(ckpt_dir, 'loss_log.txt'))
    total_epochs = opt.n_epochs + opt.n_epochs_decay
    logger.log(f'Train samples: {len(train_ds)} | Val samples: {len(val_ds)} | device: {device}')
    logger.log(f'param_csv: {opt.param_csv}')
    logger.log(f'Options: {vars(opt)}')
    logger.log(
        f'LR schedule: epochs 1-{opt.n_epochs} keep lr={opt.lr}; '
        f'epochs {opt.n_epochs + 1}-{total_epochs} decay linearly to 0'
    )

    net = build_model(in_ch=5, n_k=3, n_dmi=2, image_size=opt.image_size).to(device)
    optim = torch.optim.Adam(net.parameters(), lr=opt.lr, betas=(0.5, 0.999))
    crit = nn.CrossEntropyLoss()

    net.train()
    global_step = 0
    best_val_acc = -1.0
    for epoch in range(1, total_epochs + 1):
        if epoch <= opt.n_epochs or opt.n_epochs_decay <= 0:
            lr_now = opt.lr
        else:
            lr_now = opt.lr * (1.0 - (epoch - opt.n_epochs) / float(opt.n_epochs_decay))
        for group in optim.param_groups:
            group['lr'] = lr_now
        t0 = time.time()
        epoch_loss = 0.0
        for batch in train_loader:
            x = batch['X'].to(device, non_blocking=True)
            yk = batch['k_label'].to(device, non_blocking=True)
            yd = batch['dmi_label'].to(device, non_blocking=True)
            logit_k, logit_d = net(x)
            loss_k = crit(logit_k, yk)
            loss_d = crit(logit_d, yd)
            loss = loss_k + loss_d
            optim.zero_grad()
            loss.backward()
            optim.step()
            epoch_loss += loss.item()
            global_step += 1
            if global_step % opt.print_freq == 0:
                logger.log(
                    f'(epoch: {epoch}, iters: {global_step}, time: {time.time()-t0:.3f}) '
                    f'loss: {loss.item():.6f} K: {loss_k.item():.6f} DMI: {loss_d.item():.6f}'
                )

        avg = epoch_loss / max(1, len(train_loader))
        logger.log(f'Epoch {epoch} train finished, start validation')
        val_loss, val_k, val_dmi, val_acc = evaluate_loader(
            net, val_loader, device, crit, logger=logger, print_freq=20,
        )
        logger.log(
            f'End of epoch {epoch}/{total_epochs} | lr={lr_now:.8f} | train_loss={avg:.6f} | '
            f'val_loss={val_loss:.6f} | val_K_acc={val_k:.4f} | val_DMI_acc={val_dmi:.4f} | '
            f'val_mean_acc={val_acc:.4f} | time={time.time()-t0:.1f}s'
        )

        torch.save(net.state_dict(), os.path.join(ckpt_dir, 'latest_net.pth'))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(net.state_dict(), os.path.join(ckpt_dir, 'best_net.pth'))
            logger.log(f'New best model saved: best_net.pth (val_mean_acc={best_val_acc:.4f})')

    logger.log(f'Training done. best_val_mean_acc={best_val_acc:.4f}')


if __name__ == '__main__':
    main()
