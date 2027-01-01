# 02 MuMax3 micromagnetic evolution

This stage calls MuMax3 and runs the full workflow from parameter tables to magnetization, phase, and 0 V images.

## Scripts

| File | Role |
|------|------|
| `generate_ltem.py` | Early end-to-end generation script; can also create the orthogonal table |
| `run_detailed.py` | Current main workflow; uses `relax()` by default |
| `run_llg.py` | Same parameters, with LLG time integration for 1.2 ns |
| `run_irregular.py` | Irregular-mask samples |
| `install_test/` | MuMax3 installation smoke test |

The mesh is 256×256×1 with a 2 nm cell size. The phase thickness is 10 nm. Imaging is performed at 200 kV with ±100 μm defocus.

## Run

```bat
conda activate ltem-sim
set MUMAX3_EXE=C:\path\to\mumax3.exe

python run_detailed.py --numbers 11111111111
python run_llg.py --numbers 11111111111
python run_irregular.py
```

`run_detailed.py` and `run_llg.py` read `01_preprocessing/tables/factor_table_test_data.xlsx` by default.  
For production batch runs, switch to the full parameter table for the corresponding shape:

```bat
python run_detailed.py --table ..\01_preprocessing\tables\factor_table_2.xlsx
```

Outputs are written to `outputs/mumax3_evolution/` in this repository by default.

## Installation check

```bat
cd install_test
run_smoke_test.bat
```
