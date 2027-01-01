"""Classification dataset: (overfocus, underfocus, domain) -> K_vector & DMI type."""
import csv
import os
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T


DEFAULT_PARAM_CSV = os.path.abspath(os.path.join(
    os.path.dirname(__file__), '..', '..', 'datasets_set', 'magnetic_params_norm.csv'
))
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

K_VECTOR_CLASSES = ['(0, 0, 1)', '(0, 1, 0)', '(0, 1, 1)']
DMI_TYPE_CLASSES = ['Bulk', 'Surface']
K_VECTOR_TO_IDX = {name: i for i, name in enumerate(K_VECTOR_CLASSES)}
DMI_TYPE_TO_IDX = {name: i for i, name in enumerate(DMI_TYPE_CLASSES)}


class MagParamClsDataset(Dataset):
    def __init__(self, param_csv=None, phase='train', image_size=256, max_dataset_size=None):
        param_csv = param_csv or DEFAULT_PARAM_CSV
        if phase not in VALID_SPLITS:
            raise ValueError(f'phase must be one of {sorted(VALID_SPLITS)}, got {phase}')
        if not os.path.isfile(param_csv):
            raise FileNotFoundError(param_csv)

        rows = []
        with open(param_csv, 'r', encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            required = {'dataset', 'Number', 'images_dir', 'split', 'K_vector', 'DMI type'}
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise RuntimeError(f'{param_csv} missing columns: {sorted(missing)}')
            for row in reader:
                if row['split'] == phase:
                    rows.append(row)
        rows.sort(key=lambda r: (r['dataset'], r['Number']))
        if max_dataset_size is not None:
            rows = rows[: int(max_dataset_size)]
        if not rows:
            raise RuntimeError(f'No samples for split={phase} in {param_csv}')

        self.param_csv = param_csv
        self.phase = phase
        self.samples = []
        for row in rows:
            img_dir = resolve_images_dir(row['images_dir'])
            sid = str(row['Number'])
            k_name = row['K_vector']
            dmi_name = row['DMI type']
            if k_name not in K_VECTOR_TO_IDX:
                raise ValueError(f'unknown K_vector: {k_name}')
            if dmi_name not in DMI_TYPE_TO_IDX:
                raise ValueError(f'unknown DMI type: {dmi_name}')
            sample = {
                'dataset': row['dataset'],
                'id': sid,
                'k_name': k_name,
                'dmi_name': dmi_name,
                'k_label': K_VECTOR_TO_IDX[k_name],
                'dmi_label': DMI_TYPE_TO_IDX[dmi_name],
                'path_o': os.path.join(img_dir, f'{sid}_overfocus.png'),
                'path_u': os.path.join(img_dir, f'{sid}_underfocus.png'),
                'path_d': os.path.join(img_dir, f'{sid}_domain.png'),
            }
            for key in ('path_o', 'path_u', 'path_d'):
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
        with Image.open(s['path_o']) as im:
            over = self.tf_gray(im.convert('L'))
        with Image.open(s['path_u']) as im:
            under = self.tf_gray(im.convert('L'))
        with Image.open(s['path_d']) as im:
            domain = self.tf_rgb(im.convert('RGB'))
        x = torch.cat([over, under, domain], dim=0)  # [5,H,W]
        return {
            'X': x,
            'k_label': s['k_label'],
            'dmi_label': s['dmi_label'],
            'k_name': s['k_name'],
            'dmi_name': s['dmi_name'],
            'id': s['id'],
            'dataset': s['dataset'],
            'path': s['path_o'],
        }
