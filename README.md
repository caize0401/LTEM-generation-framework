# LTEM generation framework

This repository contains the generation and validation code for a multimodal Lorentz transmission electron microscopy (LTEM) dataset. The workflow starts from magnetic parameters and sample geometry, proceeds through MuMax3 micromagnetic evolution, electron phase calculation, and multi-defocus imaging, and then supports domain reconstruction and magnetic-parameter prediction.

The full simulated dataset contains 17,472 micromagnetic cases and 489,216 images. This repository includes only the code, parameter tables, geometry masks, and train/validation/test split indices. Large image files and model weights are not included.

## Directory layout

| Folder | Contents |
|--------|----------|
| `01_preprocessing` | Parameter encoding, orthogonal tables, geometry masks, and train/validation/test splits |
| `02_mumax3_evolution` | MuMax3 relaxation and LLG workflows, plus irregular-sample simulations |
| `03_mean_inner_potential` | Generation of 5–30 V mean-inner-potential images from existing 0 V magnetizations |
| `04_domain_reconstruction` | PyLorentz, SIPRAD-MultiInput, DiffProg-MultiCNN, and experimental-data reconstruction |
| `05_parameter_prediction` | AlexNet, ResNet50, and U-Net classifiers, plus VGG and ViT baselines |

## Environment

Simulation and reconstruction use `environment.txt` and `requirements.txt`.  
Deep-learning training uses `requirements-ml.txt`.

```bat
conda create -n ltem-sim python=3.11
conda activate ltem-sim
pip install -r requirements.txt
pip install git+https://github.com/PyLorentz/PyLorentz.git

conda create -n ltem-ml python=3.8
conda activate ltem-ml
pip install -r requirements-ml.txt
```

MuMax3 must be installed separately and requires a working CUDA setup. Specify the executable in either of the following ways:

```bat
set MUMAX3_EXE=C:\path\to\mumax3.exe
```

or add `mumax3` to PATH.

The default data root is `data/` in this repository. If the data are stored elsewhere:

```bat
set LTEM_DATA_ROOT=D:\path\to\dataset_root
set LTEM_EXP_ROOT=D:\path\to\experimental_datasets
```

`LTEM_DATA_ROOT` should contain `simulated data/LLG_shape_*`.  
`LTEM_EXP_ROOT` should contain the two Zenodo experimental-data folders.

## Recommended workflow

1. Read `01_preprocessing` and confirm the parameter tables and geometry.
2. Use `02_mumax3_evolution` to generate 0 V micromagnetic results and base images.
3. Use `03_mean_inner_potential` to generate the remaining mean-inner-potential images.
4. Use `04_domain_reconstruction` for domain-reconstruction validation.
5. Use `05_parameter_prediction` for magnetic-parameter classification.

See the README in each folder for the corresponding commands.

## Relationship between data and code

- The released simulated images, OVF files, and parameter tables are hosted on ScienceDB.
- Experimental reconstruction uses two public datasets:
  - Zenodo 10.5281/zenodo.10901581
  - Zenodo 10.5281/zenodo.14503519
- PyLorentz is an external dependency. Install it from the official repository; do not copy its source into this repository.

## Citation

If you use this code or the data generated from it, please cite the dataset paper together with MuMax3 and PyLorentz.
