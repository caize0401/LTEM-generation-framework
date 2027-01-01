"""LTEM paired dataset indexed by all_LLG_split.csv: (I, O, U) -> domain color."""
import csv
import os
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T


DEFAULT_SPLIT_CSV = str(Path(__file__).resolve().parent.parent / 'datasets_set' / 'all_LLG_split.csv')
VALID_SPLITS = {'train', 'val', 'test'}

def resolve_images_dir(images_dir):
    """Resolve CSV image folders against LTEM_DATA_ROOT when paths are relative."""
    path = Path(images_dir)
    if path.is_dir():
        return str(path)
    env_root = os.environ.get("LTEM_DATA_ROOT", "").strip()
    candidates = []
    if env_root:
        candidates.append(Path(env_root) / images_dir)
    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "data" / images_dir)
    for candidate in candidates:
        if candidate.is_dir():
            return str(candidate)
    return str(path)



class LTEMDomainDataset(Dataset):
    def __init__(self, split_csv=None, phase='train', image_size=256, max_dataset_size=None):
        split_csv = split_csv or DEFAULT_SPLIT_CSV
        if phase not in VALID_SPLITS:
            raise ValueError(f'phase must be one of {sorted(VALID_SPLITS)}, got {phase}')
        if not os.path.isfile(split_csv):
            raise FileNotFoundError(split_csv)

        rows = []
        with open(split_csv, 'r', encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            required = {'dataset', 'images_dir', 'id', 'split'}
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise RuntimeError(f'{split_csv} missing columns: {sorted(missing)}')
            for row in reader:
                if row['split'] == phase:
                    rows.append(row)

        rows.sort(key=lambda r: (r['dataset'], r['id']))
        if max_dataset_size is not None:
            rows = rows[: int(max_dataset_size)]
        if not rows:
            raise RuntimeError(f'No samples for split={phase} in {split_csv}')

        self.split_csv = split_csv
        self.phase = phase
        self.samples = []
        for row in rows:
            img_dir = resolve_images_dir(row['images_dir'])
            sid = row['id']
            sample = {
                'dataset': row['dataset'],
                'id': sid,
                'group_id': row.get('group_id', ''),
                'path_i': os.path.join(img_dir, f'{sid}_infocus.png'),
                'path_o': os.path.join(img_dir, f'{sid}_overfocus.png'),
                'path_u': os.path.join(img_dir, f'{sid}_underfocus.png'),
                'path_c': os.path.join(img_dir, f'{sid}_domain.png'),
            }
            for key in ('path_i', 'path_o', 'path_u', 'path_c'):
                if not os.path.isfile(sample[key]):
                    raise FileNotFoundError(sample[key])
            self.samples.append(sample)

        self.tf_gray = T.Compose([
            T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize((0.5,), (0.5,)),
        ])
        self.tf_rgb = T.Compose([
            T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        i = self.tf_gray(Image.open(s['path_i']).convert('L'))
        o = self.tf_gray(Image.open(s['path_o']).convert('L'))
        u = self.tf_gray(Image.open(s['path_u']).convert('L'))
        c = self.tf_rgb(Image.open(s['path_c']).convert('RGB'))
        x = torch.cat([i, o, u], dim=0)  # [3,H,W]
        return {
            'A': x,
            'B': c,
            'path': s['path_i'],
            'id': s['id'],
            'dataset': s['dataset'],
        }
