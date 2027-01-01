"""Test / inference for SIPRAD-adapted LTEM reconstructor."""
import argparse
import os

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from dataset import DEFAULT_SPLIT_CSV, LTEMDomainDataset
from models import build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--split_csv', type=str, default=DEFAULT_SPLIT_CSV)
    p.add_argument('--name', type=str, default='siprad_ltem')
    p.add_argument('--checkpoints_dir', type=str, default='./checkpoints')
    p.add_argument('--results_dir', type=str, default='./results')
    p.add_argument('--phase', type=str, default='test')
    p.add_argument('--image_size', type=int, default=256)
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--num_test', type=int, default=50)
    p.add_argument('--base', type=int, default=64)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--gpu_ids', type=str, default='0')
    p.add_argument('--epoch', type=str, default='latest')
    return p.parse_args()


def denorm(t):
    return (t.clamp(-1, 1) + 1) * 0.5


def main():
    opt = parse_args()
    device = torch.device('cpu')
    if opt.gpu_ids != '-1' and torch.cuda.is_available():
        device = torch.device(f'cuda:{opt.gpu_ids.split(",")[0]}')

    ckpt = os.path.join(opt.checkpoints_dir, opt.name, f'{opt.epoch}_net_G.pth')
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(ckpt)

    out_dir = os.path.join(opt.results_dir, opt.name, f'{opt.phase}_{opt.epoch}', 'images')
    os.makedirs(out_dir, exist_ok=True)

    ds = LTEMDomainDataset(opt.split_csv, opt.phase, opt.image_size, opt.num_test)
    loader = DataLoader(ds, batch_size=opt.batch_size, shuffle=False)

    net = build_model(3, 3, opt.base, opt.depth).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device))
    net.eval()

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= opt.num_test:
                break
            a = batch['A'].to(device)
            b = batch['B'].to(device)
            fake = net(a)
            stem = batch['id'][0]
            save_image(denorm(a[:, 0:1]), os.path.join(out_dir, f'{stem}_real_A_I.png'))
            save_image(denorm(a[:, 1:2]), os.path.join(out_dir, f'{stem}_real_A_O.png'))
            save_image(denorm(a[:, 2:3]), os.path.join(out_dir, f'{stem}_real_A_U.png'))
            save_image(denorm(fake), os.path.join(out_dir, f'{stem}_fake_B.png'))
            save_image(denorm(b), os.path.join(out_dir, f'{stem}_real_B.png'))
            if (i + 1) % 10 == 0:
                print(f'processed {i + 1}/{min(opt.num_test, len(ds))}')
    print(f'Saved to {out_dir}')


if __name__ == '__main__':
    main()
