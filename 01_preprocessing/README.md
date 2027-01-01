# 01 Preprocessing

This stage prepares the magnetic-parameter tables, sample geometry, and later training splits.

## Contents

- `tables/`: orthogonal parameter tables, test tables, and numbering rules
- `geometry/`: irregular-sample masks, plus the flipped/inverted images required by MuMax3 `imageShape`
- `splits/`: train/val/test splits by sample group, and normalized magnetic-parameter tables

## Numbering rules

The 11-digit `Number` encodes Ms, K, K direction, A, DMI, shape, aspect ratio, mean inner potential, and DMI type.  
See the following files for the full mapping:

- `tables/factor_table_2_编号规则.txt`
- `tables/编号说明.txt`

Mean inner potential is not used in the MuMax3 evolution. Each unique combination of magnetic parameters and geometry is simulated only once.

## Geometry

Regular samples include rectangles and ellipses with aspect ratios of 1:1, 3:2, and 3:1.  
Irregular samples use closed binary masks and are grouped into curved, polygonal, and mixed contours.  
Mask-processing notes are in `geometry/掩膜几何说明.txt`.

## Generate the full orthogonal table

```bat
conda activate ltem-sim
python ..\02_mumax3_evolution\generate_ltem.py --make-table tables\factor_table_orthogonal.xlsx
```

## Regenerate the training splits

Place the simulated images under `LTEM_DATA_ROOT/simulated data/`, then run:

```bat
conda activate ltem-sim
python splits\make_splits.py
python splits\make_param_tables.py
```

The split unit is a magnetic-parameter group, not an individual image. Identifiers that differ only in the 10th digit (mean inner potential) stay in the same split.
