"""Logging and per-epoch validation visualization helpers."""
import os
import time

import torch
from torchvision.utils import save_image, make_grid


def denorm(t):
    return (t.clamp(-1, 1) + 1) * 0.5


class LossLogger:
    def __init__(self, log_path):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write('================ Training Loss (%s) ================\n' %
                    time.strftime('%Y-%m-%d %H:%M:%S'))

    def log(self, message, also_print=True):
        if also_print:
            print(message)
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(message + '\n')


def _sample_stem(batch, i):
    if 'id' in batch:
        return str(batch['id'][i])
    return os.path.splitext(os.path.basename(batch['path'][i]))[0]


def save_epoch_visuals(net, loader, device, out_dir, epoch, n_images=8):
    """Save I/O/U, fake color, real color for first n_images of loader. Return mean L1."""
    os.makedirs(out_dir, exist_ok=True)
    net.eval()
    l1_sum = 0.0
    n = 0
    saved = 0
    with torch.no_grad():
        for batch in loader:
            a = batch['A'].to(device)
            b = batch['B'].to(device)
            fake = net(a)
            l1_sum += torch.nn.functional.l1_loss(fake, b, reduction='mean').item() * a.size(0)
            n += a.size(0)

            for i in range(a.size(0)):
                if saved >= n_images:
                    break
                stem = _sample_stem(batch, i)
                # per-sample panel: I | O | U | fake | real
                panel = torch.cat([
                    denorm(a[i, 0:1]).repeat(3, 1, 1),
                    denorm(a[i, 1:2]).repeat(3, 1, 1),
                    denorm(a[i, 2:3]).repeat(3, 1, 1),
                    denorm(fake[i]),
                    denorm(b[i]),
                ], dim=2)  # concat width
                save_image(panel, os.path.join(out_dir, f'epoch{epoch:03d}_{saved:02d}_{stem}.png'))
                saved += 1
            if saved >= n_images and n >= n_images:
                # still finish averaging over a limited number of batches for speed
                break
            if n >= max(n_images, 32):
                break

    # also write/update a simple HTML gallery for this epoch
    html_path = os.path.join(os.path.dirname(out_dir), 'index.html')
    imgs = sorted([f for f in os.listdir(out_dir) if f.endswith('.png')])
    # keep recent epochs' images only in listing (all files under images/)
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write('<html><head><title>Validation</title></head><body>\n')
        f.write('<h2>Validation panels (I | O | U | fake_color | real_color)</h2>\n')
        # show newest first
        for name in sorted(imgs, reverse=True)[:200]:
            f.write(f'<div><p>{name}</p><img src="images/{name}" style="max-width:100%;"/></div>\n')
        f.write('</body></html>\n')

    net.train()
    return l1_sum / max(1, n)
