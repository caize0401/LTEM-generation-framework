"""Quick smoke test: load standardized table and run forward/backward."""
import os
import sys
import tempfile

import torch
from torch.utils.data import DataLoader

from dataset import DEFAULT_PARAM_CSV, MagParamClsDataset
from models import build_model


def main():
    param_csv = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PARAM_CSV
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'param_csv={param_csv}')
    print(f'device={device}')

    train_ds = MagParamClsDataset(param_csv, 'train', image_size=128, max_dataset_size=8)
    val_ds = MagParamClsDataset(param_csv, 'val', image_size=128, max_dataset_size=4)
    test_ds = MagParamClsDataset(param_csv, 'test', image_size=128, max_dataset_size=4)
    print(f'subset sizes train/val/test = {len(train_ds)}/{len(val_ds)}/{len(test_ds)}')

    loader = DataLoader(train_ds, batch_size=2, shuffle=True)
    batch = next(iter(loader))
    print(f'batch X={tuple(batch["X"].shape)} k={batch["k_label"].tolist()} dmi={batch["dmi_label"].tolist()}')

    net = build_model(in_ch=5, n_k=3, n_dmi=2, image_size=128).to(device)
    x = batch['X'].to(device)
    yk = batch['k_label'].to(device)
    yd = batch['dmi_label'].to(device)
    logit_k, logit_d = net(x)
    assert logit_k.shape == (x.size(0), 3), logit_k.shape
    assert logit_d.shape == (x.size(0), 2), logit_d.shape
    loss = torch.nn.functional.cross_entropy(logit_k, yk) + torch.nn.functional.cross_entropy(logit_d, yd)
    loss.backward()
    print(f'forward/backward OK, loss={loss.item():.4f}')

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 'tmp.pth')
        torch.save(net.state_dict(), path)
        net2 = build_model(in_ch=5, n_k=3, n_dmi=2, image_size=128).to(device)
        net2.load_state_dict(torch.load(path, map_location=device))
        with torch.no_grad():
            out_k, out_d = net2(x)
        assert out_k.shape == logit_k.shape and out_d.shape == logit_d.shape
        print('save/load OK')

    print('SMOKE TEST PASSED')


if __name__ == '__main__':
    main()
