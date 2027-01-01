# PyLorentz reconstruction

Install PyLorentz first:

```bat
pip install git+https://github.com/PyLorentz/PyLorentz.git
```

Run TIE reconstruction on the simulated test set:

```bat
conda activate ltem-sim
python evaluate_pylorentz.py --name pylorentz_tie --phase test
```

Reconstruct from prepared in-focus / overfocus / underfocus images:

```bat
python reconstruct_domains.py --help
```
