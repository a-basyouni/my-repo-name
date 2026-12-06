# Code

Our own code for the persistent-erasure study. Third-party victim models
(JDT3D, CenterPoint via `mmdetection3d`) and the nuScenes dataset are external
and are not included here (see the top-level `README.md`).

| Folder / file | Contents |
|---|---|
| `src/reclat/` | The Python package: replay harness, attack, state capture and swap, metrics, figure style. |
| `scripts/` | Entry points, one experiment each. |
| `IMPLEMENTATION_LOG.md` | Every setup and experiment step, in order, with commands and results. |
| `requirements.txt` | Python dependencies. |

## Running

```bash
pip install -r requirements.txt          # Python 3.10 environment
PYTHONPATH=src python scripts/<name>.py --help
```

Each script writes timestamped files under `../results/`. Output paths come
from `reclat/paths.py`; scripts do not build them by hand. Timestamps are
`YYYYMMDD_HHMMSS` local time, and files from one run share one timestamp.

GPU scripts need a CUDA device plus the JDT3D and CenterPoint weights in place.
The pure-analysis scripts (`stats_*`, `plot_*`) run on CPU from the result
files already in `../results/`.

## Script groups

- `check_*` sensor geometry, raycast, timing, and accuracy checks that validate
  the physical model.
- `exp_03`..`exp_07` the attack and the tracking-by-detection comparison.
- `exp_13`, `exp_24`, `exp_25` the mechanism (causal control, decoder probes).
- `exp_18`, `exp_19`, `exp_27`..`exp_34` physical realism, black-box targeting,
  decoy realism and budget.
- `exp_11`, `exp_32` the closed-loop safety result.
- `exp_09`, `exp_10`, `exp_12`, `exp_14`, `exp_37`, `exp_38`, `exp_47`, `exp_48`,
  `exp_49`, `exp_51` the defense study.
- `stats_*` confidence intervals, population rate, placement analyses.
- `plot_*`, `viz_*` the paper figures.

See the top-level `README.md` for the full figure and table to experiment map,
and for the list of experiments deliberately left out of this submission.
