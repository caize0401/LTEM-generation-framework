"""Quick smoke test: load split CSV and run forward/backward on a tiny subset."""
import os
import sys
import tempfile

import torch
from torch.utils.data import DataLoader

from dataset import DEFAULT_SPLIT_CSV, LTEMDomainDataset
from models import build_model


def main():
    split_csv = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SPLIT_CSV
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'split_csv={split_csv}')
    print(f'device={device}')

    train_ds = LTEMDomainDataset(split_csv, 'train', image_size=128, max_dataset_size=8)
    val_ds = LTEMDomainDataset(split_csv, 'val', image_size=128, max_dataset_size=4)
    test_ds = LTEMDomainDataset(split_csv, 'test', image_size=128, max_dataset_size=4)
    print(f'subset sizes train/val/test = {len(train_ds)}/{len(val_ds)}/{len(test_ds)}')

    loader = DataLoader(train_ds, batch_size=2, shuffle=True)
    batch = next(iter(loader))
    print(f'batch A={tuple(batch["A"].shape)} B={tuple(batch["B"].shape)} id={batch["id"]}')

    net = build_model(3, 3, base=32, depth=3).to(device)
    x = batch['A'].to(device)
    y = batch['B'].to(device)
    fake = net(x)
    assert fake.shape == y.shape, (fake.shape, y.shape)
    loss = torch.nn.functional.l1_loss(fake, y)
    loss.backward()
    print(f'forward/backward OK, loss={loss.item():.4f}')

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 'tmp.pth')
        torch.save(net.state_dict(), path)
        net2 = build_model(3, 3, base=32, depth=3).to(device)
        net2.load_state_dict(torch.load(path, map_location=device))
        with torch.no_grad():
            out = net2(x)
        assert out.shape == y.shape
        print('save/load OK')

    print('SMOKE TEST PASSED')


if __name__ == '__main__':
    main()
