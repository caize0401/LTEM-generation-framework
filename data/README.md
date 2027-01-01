# Data directory

This repository does not include the large image files. Extract the released data here, or set `LTEM_DATA_ROOT` / `LTEM_EXP_ROOT`.

Recommended layout:

```text
data/
  simulated data/
    LLG_shape_1_1/
    LLG_shape_1_2/
    LLG_shape_2_1/
    LLG_shape_2_2/
    LLG_shape_3_x/
    relax_shape_1_1/
  experimental/
    zenodo_10901581_AI_enabled_Lorentz_microscopy/
    zenodo_14503519_phase_retrieval_Lorentz_TEM/
  test_data/
```

Each simulated subset typically contains `data/`, `images/`, parameter tables, and metadata.  
Training scripts locate images through the relative paths `simulated data/.../images` stored in the CSV files.
