# 03 Imaging at different mean inner potentials

Mean inner potential does not participate in the micromagnetic evolution. This folder starts from the saved 0 V magnetic phase and sample mask, adds the electrostatic phase for 5, 10, 15, 20, 25, and 30 V, and then repropagates the wave to obtain underfocus and overfocus images. Domain images and in-focus images are reused from the 0 V results.

## Scripts

| File | Corresponding data |
|------|--------------------|
| `render_innerpotential_images.py` | `LLG_shape_1_1` |
| `render_shape_2_1_images.py` | `LLG_shape_2_1` |
| `render_shape_3to2_images.py` | `LLG_shape_1_2` and `LLG_shape_2_2` |
| `render_shape_3_x_images.py` | `LLG_shape_3_x` |
| `build_relax_select.py` | Select converged relaxed samples and generate images at 7 inner-potential levels |

## Before running

Place the corresponding subset under `LTEM_DATA_ROOT/simulated data/`, and make sure each sample directory already contains:

- `phase/phase_components.npz`
- `magnetization/plane_magnetization.npz`
- `images/domain.png`
- `images/infocus.png`

## Run

```bat
conda activate ltem-sim
python render_innerpotential_images.py
python render_shape_2_1_images.py
python render_shape_3to2_images.py LLG_shape_1_2
python render_shape_3to2_images.py LLG_shape_2_2
python render_shape_3_x_images.py
python build_relax_select.py
```
