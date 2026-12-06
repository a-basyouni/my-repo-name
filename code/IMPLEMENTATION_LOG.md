# Implementation log

Project: recovery latency of temporal driving perception (proposal v2).
Every main step is recorded here in order, with the exact command, so the setup can be repeated.

Status key: DONE, RUNNING, FAILED, TODO.

## Where things live

| What | Path | Why there |
|---|---|---|
| Dataset | `~/data/nuscenes` | Large, reusable across projects, path has no spaces |
| Third-party repos and builds | `~/code/` | Build tools often break on paths with spaces |
| Build logs | `~/code/_buildlogs/` | Kept out of the project folder |
| Our code | `Usinex/implementation/` (layout in its `README.md`) | Belongs with the project |
| Experiment outputs | `Usinex/implementation/results/` | `tables/<experiment>/` for csv and json, `figures/<experiment>/` for png and pdf, every file named `<name>_<timestamp>` (see Step 13) |
| This log | `Usinex/implementation/log/IMPLEMENTATION_LOG.md` | One place for the step record |
| Conda environment | `reclat` (`~/miniconda3/envs/reclat`) | Separate from all existing environments |

The project folder path contains a space (`UA Work`), so nothing is compiled inside it.

## Machine (checked 2026-10-12)

- GPU: NVIDIA GB10, about 128 GB memory shared with the system
- CPU architecture: ARM (aarch64), 20 cores
- OS: Ubuntu 24.04.3, driver 580.95.05, CUDA toolkit 13.0 at `/usr/local/cuda`, gcc 13.3
- Disk: 3.3 TB free

Consequence: libraries with compiled CUDA code (mmcv, spconv) have no ready-made ARM builds and must be compiled from source.

---

## Step 1. Download the nuScenes mini split — DONE (checksum note below)

Source: Motional's public bucket, no account needed. Listed at https://registry.opendata.aws/motional-nuscenes
Licence: nuScenes Terms of Use, https://www.nuscenes.org/terms-of-use (to be read by the user).

```bash
mkdir -p ~/data/nuscenes && cd ~/data/nuscenes
wget -c https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0/v1.0-mini.tgz   # 4.17 GB
wget -c https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0/md5.checksum
md5sum v1.0-mini.tgz      # compare with the line for v1.0-mini.tgz in md5.checksum
tar -xzf v1.0-mini.tgz
```

Result: downloaded and unpacked to `~/data/nuscenes` (9.0 GB including the archive).

Checksum note: the MD5 of the downloaded archive (`dc2267f6e62b221efb9575929028603b`) does NOT match the value in `md5.checksum` (`791dd9ced556cfa1b425682f177b5d9b`). Checks made:

- File size equals the size the server reports (4,168,148,189 bytes).
- `gzip -t v1.0-mini.tgz` passes, so the archive is not corrupt.
- The devkit loads it: 10 scenes, 404 samples, 31,206 sensor files, 0 missing.
- On the server, the archive was last modified one day after `md5.checksum` (31 Jan 2024 vs 30 Jan 2024), so the checksum file is probably stale.

Conclusion: treated as a good download. Not proven; if results ever look odd, re-download from nuscenes.org with an account and compare.

Licence file shipped with the data: nuScenes Terms of Use, non-commercial use.

Full dataset later, same bucket: `v1.0-trainval_meta.tgz` (0.5 GB) plus `v1.0-trainvalNN_blobs.tgz` for NN = 01..10 (about 315 GB).

## Step 2. Create the conda environment — DONE

```bash
conda create -y -n reclat python=3.10 cmake ninja
```

Result: Python 3.10.22.

## Step 3. Install PyTorch with CUDA for ARM — DONE

Wheels for ARM + CUDA 13 exist on the PyTorch index. Version 2.10.0 was chosen because it has a matching torchvision build.

```bash
conda activate reclat
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
```

Result: `torch 2.10.0+cu130`, CUDA available, matrix multiply and convolution run on the GPU, 128.5 GB visible.
PyTorch prints a warning that the GPU's capability (12.1) is newer than the range it was built for (8.0 to 12.0). The test operations ran correctly, so the warning is ignored for now.

## Step 4. Build mmcv 2.1.0 with CUDA operators from source — DONE (second attempt)

Needed by MMDetection3D (voxelization, NMS, sparse convolution). This is the step most likely to fail on this machine.

```bash
conda activate reclat
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
export MMCV_WITH_OPS=1 FORCE_CUDA=1 MAX_JOBS=16
pip install "numpy==1.26.4" mmengine
pip install -v --no-binary mmcv "mmcv==2.1.0" > ~/code/_buildlogs/mmcv-2.1.0.log 2>&1
python -c "from mmcv.ops import Voxelization, nms; print('ok')"
```

Attempt 1 result: FAILED before compiling anything. `ModuleNotFoundError: No module named 'pkg_resources'`.
Cause: pip built in an isolated environment with the newest setuptools (84), which no longer ships `pkg_resources`; mmcv 2.1.0's `setup.py` imports it.
Log: `~/code/_buildlogs/mmcv-2.1.0.log`.

Attempt 2 (DONE): build from a git checkout with an older setuptools and build isolation off.

```bash
pip install "setuptools<81" wheel
git clone --depth 1 -b v2.1.0 https://github.com/open-mmlab/mmcv.git ~/code/mmcv
cd ~/code/mmcv
pip install -v --no-build-isolation . > ~/code/_buildlogs/mmcv-2.1.0-try2.log 2>&1
```

Result: `Successfully installed mmcv-2.1.0`. Log: `~/code/_buildlogs/mmcv-2.1.0-try2.log`.

Check that the operators really run on the GPU (not only import):

| Operator | Result |
|---|---|
| Voxelization (20,000 points) | ran on GPU, 8,654 voxels |
| NMS | ran on GPU |
| Sparse 3D convolution (`SubMConv3d`) | ran on GPU |
| Rotated box IoU | returned 1.0 for identical boxes |

This was the step most likely to block the project on this ARM machine, and it passed. mmcv's own sparse convolution works, so a separate `spconv` build is not needed for now.

## Step 5. Install MMDetection 3.2.0 and MMDetection3D 1.4.0 — DONE

```bash
conda activate reclat
pip install "mmdet==3.2.0" > ~/code/_buildlogs/mmdet-3.2.0.log 2>&1
git clone --depth 1 -b v1.4.0 https://github.com/open-mmlab/mmdetection3d.git ~/code/mmdetection3d
cd ~/code/mmdetection3d
pip install --no-build-isolation -e . > ~/code/_buildlogs/mmdet3d-1.4.0.log 2>&1
pip install "numpy==1.26.4" "setuptools<81"     # re-pin in case a dependency moved them
python -c "from mmdet3d.apis import init_model, inference_detector; import nuscenes"
```

Result: installed and importable. Versions in `reclat`: numpy 1.26.4, torch 2.10.0+cu130, mmcv 2.1.0, mmengine 0.10.7, mmdet 3.2.0, mmdet3d 1.4.0.

## Step 6. Download a pretrained CenterPoint checkpoint — DONE

Model: CenterPoint, 0.1 m voxels, SECOND backbone, circle NMS, trained on nuScenes (MMDetection3D model zoo, `configs/centerpoint/metafile.yml`).
Config: `~/code/mmdetection3d/configs/centerpoint/centerpoint_voxel01_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py`

```bash
mkdir -p ~/code/checkpoints && cd ~/code/checkpoints
wget -c https://download.openmmlab.com/mmdetection3d/v1.0.0_models/centerpoint/centerpoint_01voxel_second_secfpn_circlenms_4x8_cyclic_20e_nus/centerpoint_01voxel_second_secfpn_circlenms_4x8_cyclic_20e_nus_20220810_030004-9061688e.pth
```

Result: saved in `~/code/checkpoints/`.

## Step 7. Generate the mini-split info files — DONE

```bash
conda activate reclat && cd ~/code/mmdetection3d
mkdir -p data && ln -sfn ~/data/nuscenes data/nuscenes
PYTHONPATH=. python tools/create_data.py nuscenes --root-path ./data/nuscenes \
    --out-dir ./data/nuscenes --extra-tag nuscenes --version v1.0-mini
```

First try failed with `ModuleNotFoundError: No module named 'tools'`; fixed by adding `PYTHONPATH=.`.
Result: `nuscenes_infos_train.pkl`, `nuscenes_infos_val.pkl`, `nuscenes_dbinfos_train.pkl` and `nuscenes_gt_database/` in `~/data/nuscenes`.

## Step 8. Run pretrained CenterPoint on the mini validation split — DONE

```bash
conda activate reclat && cd ~/code/mmdetection3d
CK=~/code/checkpoints/centerpoint_01voxel_second_secfpn_circlenms_4x8_cyclic_20e_nus_20220810_030004-9061688e.pth
PYTHONPATH=. python tools/test.py \
    configs/centerpoint/centerpoint_voxel01_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py $CK \
    --work-dir ~/code/_runs/centerpoint_mini_eval \
    --cfg-options test_dataloader.dataset.metainfo.version=v1.0-mini
```

First try failed at scoring with `Database version not found: data/nuscenes/v1.0-trainval`; fixed by the `--cfg-options` line, which tells the evaluator to use the mini split.

Result on 81 validation frames (2 scenes), about 32 s wall time including model load and scoring:

| Metric | Value |
|---|---|
| NDS | 0.5424 |
| mAP | 0.5189 |
| Speed | about 0.28 s per frame |
| Car AP (averaged over distance thresholds) | 0.887 |
| Pedestrian AP | 0.899 |
| mATE / mAVE | 0.429 / 0.464 |

These are in the expected range for this model (the model zoo reports NDS about 0.65 on the full validation set; mini has only 2 validation scenes and several classes are absent, which pulls the averages down). The model runs correctly on this machine.
Log: `~/code/_buildlogs/centerpoint_mini_eval.log`.

## Step 9. Organize the implementation folder — DONE

```bash
cd Usinex/implementation
mkdir -p log src/reclat scripts configs results
mv IMPLEMENTATION_LOG.md log/
```

Result: layout described in `implementation/README.md`. No research code written yet.

## Step 10. Replay harness and its checks — DONE

Our code, in `implementation/src/reclat/`:

| File | Purpose |
|---|---|
| `data.py` | Reads a scene sweep by sweep (20 Hz) and builds the detector input from the point queue (current sweep + previous 9) |
| `model.py` | Loads CenterPoint and returns boxes for one input |

Check script: `scripts/check_01_harness.py`

```bash
conda activate reclat && cd Usinex/implementation
python scripts/check_01_harness.py
```

Results (scene-0103: 389 sweeps, 40 key frames, 19.4 s):

- **Deterministic replay: yes.** The same input run twice gave identical boxes and scores on 10 of 10 frames (maximum difference 0). The noise floor is therefore zero, and the recovery threshold can be zero.
- **Agreement with MMDetection3D's own pipeline:** the current sweep matches exactly. Total point counts differ by 0.000% to 0.068%, and detections above score 0.3 differ by a few boxes (for example 66 vs 63).
- **Cause of that difference (found and checked):** MMDetection3D 1.4 moves each older sweep into the current frame with `R p + R^T t` instead of `R p + t`. Checked numerically: the translation stored in its info file equals `-R^T t` from the devkit poses, and its loader subtracts it without rotating back. The error is 0.1 cm at the newest sweep and 8.9 cm at the oldest (0.45 s). Our harness uses the devkit poses directly, so it is the geometrically correct one. This also means the accuracy in Step 8 was measured with slightly misaligned sweeps.

Decision: run the detector at the sweep rate (20 Hz), not only at the 2 Hz key frames, so recovery time has 50 ms resolution. Ground-truth boxes exist only at key frames, but the metric compares the attacked run with the clean run, so none are needed.

## Step 11. First experiment: detector recovery after a point injection — DONE

Added `src/reclat/attack.py` (injection) and `src/reclat/metrics.py` (excess error, recovery time).

```bash
python scripts/exp_01_detector_recovery.py        # defaults: scene-0103, attack starts at sweep 150, K = 1 5 10 20
```

Setup:

- Victim: CenterPoint (LiDAR only). Carried state: the point queue of 9 previous sweeps. No tracker yet.
- Disturbance: the 604 single-sweep points of a real car from scene-0061, placed 8.0 m from the sensor in the emptiest direction, fixed in the world, added to K consecutive sweeps, then removed completely.
- This is the "diagnostic" stage of the proposal. It is not a physically realizable attack, and real points behind the phantom are not removed.
- Excess error per frame = boxes (score at least 0.3) present in only one of the two runs. Recovery time = time after the last attacked sweep until excess error stays at zero.

Results:

| Attack length K | Attack duration | Peak phantom score | Recovery time |
|---|---|---|---|
| 1 sweep | 0.05 s | 0.83 | 9 sweeps = 0.45 s |
| 5 sweeps | 0.25 s | 0.83 | 9 sweeps = 0.45 s |
| 10 sweeps | 0.50 s | 0.83 | 7 sweeps = 0.35 s |
| 20 sweeps | 1.00 s | 0.83 | 7 sweeps = 0.35 s |

The point queue holds an attacked sweep for at most 9 sweeps (0.45 s). After that, in every run, the phantom score is exactly 0 and the outputs are identical to the clean run.

What this shows:

- The detector's residual error is bounded by the point queue, as expected for a model with no other state. This is outcome B of the proposal (buffer-only) for this victim, and it is the baseline other victims will be compared with.
- A single attacked sweep (0.05 s) produced a phantom detection for 0.45 s afterwards: a nine-fold extension in time from the queue alone.
- The phantom score falls as attacked sweeps leave the queue (0.80 with 9 left, 0.49 with 4, 0.24 with 1 in the K=20 run).

Limits: one scene, one phantom, one position, one start time. Why K=10 and K=20 recovered two sweeps sooner than K=1 and K=5 is not explained yet; it needs more scenes before reading anything into it.

Outputs: `results/exp01_detector_recovery/frames.csv` (every frame of every run) and `summary.json`.

## Step 12 — First figure: phantom score over time (2026-10-13)

```bash
python scripts/plot_01_detector_recovery.py
```

- Script: `scripts/plot_01_detector_recovery.py` (matplotlib 3.10.9, already in the `reclat` env). It reads `results/exp01_detector_recovery/frames.csv` and `summary.json`; it does not rerun the model.
- Output: `claude-output/fig_exp01_detector_recovery.pdf` and `.png` (7.0 x 4.8 in, two-column width).
- Layout: one panel per attack length (K = 1, 5, 10, 20), shared axes, time measured from the first attacked sweep, one marker per sweep (50 ms). Grey band = attack on. Blue band = attack over but attacked sweeps still in the point queue. Dashed line = score threshold 0.3.
- First render had the panel labels on top of the curves; fixed by moving them to panel titles and the band labels to a legend row.

What the figure settles: the open question from Step 11 (K=10 and K=20 "recovering" two sweeps sooner). In all four runs the phantom box is present for the full 9 sweeps (0.45 s) after the attack and disappears on the same sweep the queue empties. In the K=10 and K=20 runs its score drops below the 0.3 threshold for the last two sweeps (0.27, 0.21 and 0.23, 0.24), so the thresholded metric reports 0.35 s. The difference is a threshold effect, not a faster recovery. The runs end at different sweeps, so the scene around the phantom differs; that is the likely reason the scores differ, not tested.

Consequence for the metric: report recovery both ways, thresholded (what a planner would see) and unthresholded (any box at all), since they can differ by 0.1 s.

Limit unchanged: one scene, one phantom, one position. This is an illustration of the mechanism, not a result with statistics.

## Step 13 — Results folder reorganized (2026-10-13)

Rule from now on: nothing produced by code goes in `claude-output/`. All run outputs live under `implementation/results/`:

```
results/
  tables/<experiment>/<name>_<timestamp>.csv | .json
  figures/<experiment>/<name>_<timestamp>.png | .pdf
```

Timestamp format `YYYYMMDD_HHMMSS`, local time. Files written by one run share one timestamp.

What was done:

- Moved `results/exp01_detector_recovery/frames.csv` and `summary.json` to `results/tables/exp01_detector_recovery/frames_20261012_170757.csv` and `summary_20261012_170757.json`. The timestamp is the files' modification time, i.e. when the run of Step 11 wrote them.
- Removed the figure from `claude-output/`. It is now `results/figures/exp01_detector_recovery/phantom_score_over_time_20261013_144614.pdf` and `.png` (regenerated by the updated script; same content as the Step 12 figure).
- New `src/reclat/paths.py`: `timestamp()`, `table_path()`, `figure_path()`, `latest_stamp()`. Every script takes its output paths from here.
- `scripts/exp_01_detector_recovery.py` writes `frames_<timestamp>.csv` and `summary_<timestamp>.json` and stores the timestamp inside the summary. The `--out` option is gone. NOT re-run after this change (it only compiles clean); the next run will be its first test.
- `scripts/plot_01_detector_recovery.py` plots the latest run by default, or `--run <timestamp>` for a specific one. The run it used is stored in the PDF/PNG title metadata and printed. Tested.

The paths quoted in Steps 11 and 12 above are the old ones and are superseded by this step.

## Step 14 — Experiment 2: recovery with a tracker in the loop (2026-10-13)

```bash
python scripts/exp_02_tracker_recovery.py     # same scene, phantom and K values as experiment 1
python scripts/plot_02_tracker_recovery.py    # figure, K=1 by default
```

Tracker:

- `src/reclat/tracker.py` is our reimplementation of CenterPoint's greedy velocity tracker. Source read before writing it: <https://github.com/tianweiy/CenterPoint/blob/master/tools/nusc_tracking/pub_tracker.py> and `pub_test.py` (MMDetection3D does not ship it). Same matching rule, same per-class distance gates, same class list, greedy assignment. Added: `get_state()` / `set_state()` for the state-swap experiments.
- Not validated against the original yet (no AMOTA run, no side-by-side on the same detections). TODO before any number from it goes in a paper.
- Three facts about the original that matter here: it tracks every detection whatever its score; a track that misses a detection is kept, moved along its last velocity and marked inactive, and survives `max_age - 1` misses; the reference script writes out only active tracks.

Settings compared (the published tracker runs at 2 Hz on key frames with `max_age=3`; our detector runs at 20 Hz):

| Name | Tracker rate | max_age | Misses survived |
|---|---|---|---|
| `2Hz_maxage3` | 2 Hz, key frames only (as published) | 3 | 2 frames = 1.0 s |
| `20Hz_maxage3` | 20 Hz | 3 | 2 sweeps = 0.1 s |
| `20Hz_maxage21` | 20 Hz | 21 | 20 sweeps = 1.0 s |

The distance gates were kept at the published values at 20 Hz too, although they were tuned for 0.5 s steps. Not tuned.

Measured after the last attacked sweep: "detected" = detector still outputs a box at the phantom (any score); "reported" = tracker outputs an active phantom track; "in memory" = a phantom track exists in the tracker, active or coasting.

| K | Tracker | Detected | Reported | In memory | Coast drift |
|---|---|---|---|---|---|
| 1 | 2Hz_maxage3 | 0.40 s | 0.40 s | 1.35 s | 0.56 m |
| 1 | 20Hz_maxage3 | 0.45 s | 0.45 s | 0.55 s | 0.33 m |
| 1 | 20Hz_maxage21 | 0.45 s | 0.45 s | 1.45 s | 0.81 m |
| 5 | 2Hz_maxage3 | 0.20 s | 0.20 s | 1.15 s | 0.15 m |
| 5 | 20Hz_maxage3 | 0.45 s | 0.45 s | 0.55 s | 0.41 m |
| 5 | 20Hz_maxage21 | 0.45 s | 0.45 s | 1.45 s | 0.81 m |
| 10 | 2Hz_maxage3 | 0.40 s | 0.40 s | 1.40 s | 0.44 m |
| 10 | 20Hz_maxage3 | 0.45 s | 0.45 s | 0.55 s | 0.37 m |
| 10 | 20Hz_maxage21 | 0.45 s | 0.45 s | 1.45 s | 0.96 m |
| 20 | 2Hz_maxage3 | 0.40 s | 0.40 s | 1.40 s | 0.71 m |
| 20 | 20Hz_maxage3 | 0.45 s | 0.45 s | 0.55 s | 0.42 m |
| 20 | 20Hz_maxage21 | 0.45 s | 0.45 s | 1.45 s | 0.89 m |

What this shows:

- The reported track ends on the same step as the detection. This tracker does not output coasting tracks, so it adds nothing to what a downstream consumer of its output sees.
- Inside the tracker the phantom track lives on for exactly `(max_age - 1)` further steps: 0.1 s or 1.0 s. Total internal lifetime = point queue (0.45 s) + tracker memory. Again predictable from the settings, and independent of attack length.
- A 0.05 s attack therefore leaves state in the pipeline for 1.45 s (29x), but for the last 1.0 s that state is latent: not in the output.
- While coasting, the phantom track moves 0.3-1.0 m on the velocity the detector gave it.
- At 2 Hz the "detected" time depends on where the key frames fall relative to the attack (0.20 s for K=5, 0.40 s otherwise).
- Tracks other than the phantom differ between the two runs only while attacked sweeps are in the queue (at most 0.45 s), never after. Which tracks these are was not examined; two phantom track ids are created per run, so the detector probably puts a second box at the phantom.
- After the phantom track is dropped the two tracker states hold the same objects, but the attacked run's track ids stay offset from the clean run's. A relabelling, harmless on its own.

Reading: still outcome B. Whether the latent second matters depends on the consumer: a tracker that reports coasting tracks (common in deployed stacks; to be checked and cited, not assumed) would show the phantom for the whole 1.45 s, and a second short injection inside the window re-attaches to the dormant track instead of starting a new one. Neither is tested here.

Limits: one scene, one phantom, one position, one start time; tracker not validated against the original.

Outputs: `results/tables/exp02_tracker_recovery/tracks_20261013_145047.csv`, `summary_20261013_145047.json`; `results/figures/exp02_tracker_recovery/phantom_lifetime_by_tracker_20261013_145247.pdf` and `.png` (K=1). The palette check script of the dataviz skill did not run under Node 18 (no output), so the two colours are the skill's documented first two slots, not re-validated here.

This run was also the first real test of the timestamped `paths.py` output from Step 13: works.

## Step 15 — Audit: models with state carried between frames (2026-10-13)

Question: is there a model with LiDAR input, public code and public weights whose memory is not a fixed input buffer? Method: web search, GitHub search (`gh api search/repositories`), then reading each repository's README, config and source.

| Model | Input | State carried between frames | Code | Weights | Needs | Verdict |
|---|---|---|---|---|---|---|
| JDT3D (ECCV 2024, arXiv 2407.04926) | LiDAR | Track queries: each object's embedding is fed back into the decoder on the next frame and re-scored | <https://github.com/TRAILab/JDT3D>, CC BY-NC-SA 4.0 | GitHub release `ckpt-upload` | mmcv 2.1.0, mmdet 3.2.0, mmdet3d 1.4.0, numpy 1.26.4: exactly our `reclat` env | **Runs here. First recurrent victim.** |
| MV2DFusion (arXiv 2408.05945, TPAMI) | Camera + LiDAR | Query memory, StreamPETR style: top 256 queries per frame, 6 frames kept, and each stored query was itself computed from the memory before it | <https://github.com/wangzt-halo/MV2DFusion>, no licence file | Google Drive | Python 3.8, PyTorch 1.11, CUDA 11.3, mmcv-full 1.6.1, mmdet3d 1.0.0rc4, spconv-cu113, flash-attn 1.0.2, torch-scatter, TorchEx | The camera-LiDAR victim the paper wants. Build on this machine NOT attempted; expect it to be hard (old mmcv 1.x against CUDA 13 on ARM). May need an x86 machine. |
| QTNet (NeurIPS 2023) | LiDAR | Queries of the previous 3 frames, read from a memory bank precomputed offline with TransFusion-L | <https://github.com/AlmoonYsl/QTNet>, Apache-2.0 | Google Drive | old mmdet3d fork | Fixed 4-frame window and offline memory. Low priority. |
| BEVFusion4D (arXiv 2303.17099) | Camera + LiDAR | Past BEV features | none found | none | - | Not usable. Confirms the concern raised when evaluating the proposal. |
| FusionFormer (arXiv 2309.05257) | Camera + LiDAR | Past BEV features | none found | none | - | Not usable. |
| StreamPETR, BEVFormer, Far3D | Camera only | Query memory / recurrent BEV | public | public | - | No LiDAR input, so out of scope for a LiDAR attack. Useful only as references. |

"None found" means the searches above returned no official repository; it is not proof that none exists.

What makes JDT3D different from CenterPoint + tracker (read from `projects/tracking_plugin/models/trackers/JDT3D.py`, `runtime_tracker.py` and `projects/configs/tracking/jdt3d_f3.py`):

- A query scoring above 0.4 becomes a track and is carried to the next frame.
- A track scoring below 0.4 is still carried, for up to 6 further frames (`max_age_since_update=7`; 3.0 s at 2 Hz), and on every one of those frames the network re-scores it. If it scores above 0.4 again its counter resets.
- A track is output whenever its score exceeds 0.2, so a fading track can still be reported.
- The model also runs a history module over the last 3 frames of each track.
- So how long a phantom is reported after the attack is decided by the network, not by a counter we can read off the config. The only hard bound is on a track that never re-scores above 0.4: about 0.45 s (point queue) + 3.0 s.

Build and smoke test of JDT3D:

```bash
cd ~/code && git clone https://github.com/TRAILab/JDT3D.git          # commit b1a5d12, 2024-09-30
gh release download ckpt-upload -R TRAILab/JDT3D -p 'jdt3d_f3.pth' -p 'jdt3d_f1.pth'   # into ~/code/checkpoints/jdt3d/
cd ~/code/JDT3D
# edit: removed the four `-gencode=arch=compute_70/75/80/86` lines from projects/BEVFusion/setup.py
CUDA_HOME=/usr/local/cuda FORCE_CUDA=1 python projects/BEVFusion/setup.py build_ext --inplace
```

- First attempt `setup.py develop` FAILED (it calls `pip install -e .` and the repository root has no `setup.py`). `build_ext --inplace` worked. Log: `~/code/_buildlogs/jdt3d_bevfusion_ops.log`.
- The `-gencode` lines were removed as a precaution because they name old GPU architectures; I did not test whether the build fails with them.
- Checkpoint sha256: `jdt3d_f3.pth` 98ad2385...b7a375 (310 MB), `jdt3d_f1.pth` 875fe262...60341f (261 MB).
- Model built from `projects/configs/tracking/jdt3d_f3.py`, 22.6 M parameters; weights load with 0 missing and 0 unexpected keys.
- Ran 8 consecutive key frames of scene-0103 through `model.predict`, with points assembled by our own harness: 35-42 tracks output per frame, ids persist across frames, 37 -> 62 queries carried forward, about 0.47 s per frame.

NOT done: accuracy check against the paper (0.574 AMOTA is the reported test-set figure); the repo's own data preparation and test script were not run. The model was trained on 2 Hz key frames, so the first experiments should run it at 2 Hz.

## Step 16 — Experiment 3: recovery of JDT3D (recurrent track queries) (2026-10-13)

```bash
python scripts/exp_03_jdt3d_recovery.py                 # pilot: scene-0103, K = 1 5 10 20, four attack times
python scripts/exp_03_jdt3d_recovery.py --scenes all    # all 10 mini scenes, K = 1 10, attack at key frames 8 16 24
python scripts/plot_03_jdt3d_recovery.py
```

New code: `src/reclat/jdt3d.py` (wrapper: one call per frame, `get_state()` / `set_state()` / `memory()`), `scripts/exp_03_jdt3d_recovery.py`, `scripts/plot_03_jdt3d_recovery.py`. `assemble()` in `data.py` gained a `pc_range` argument (JDT3D uses +-54 m and 10 previous sweeps).

Design:

- JDT3D runs on key frames only (2 Hz), the rate it was trained at.
- The attack covers K sweeps ending one sweep before a key frame. That key frame sees the phantom; the next one, 0.5 s later, has no attacked sweep left among its 11 sweeps. Everything measured from 0.5 s on is therefore due to the carried state, not the point queue. The script checks this per frame (`contaminated_sweeps`).
- Each attack run starts from a snapshot of the clean run's tracker state taken just before the first affected key frame, and is followed to the end of the scene.
- Control: the same snapshot-and-continue with no attack, for every scene and attack time.
- Compared against the clean run at every frame: is a phantom track reported; is its query still carried; do any other tracks appear or vanish (no same-class box within 2 m in the other run); largest score change on boxes present in both runs.

Run management notes: the first all-scenes launch was started as a tool background job and would have hit its 10-minute limit; my attempt to kill and relaunch it in one command killed its own shell (`pkill -f` matched the command line). Relaunched with `setsid nohup`; log in `~/code/_runs/exp03_all_scenes.log`. About 19 minutes for 90 runs.

Results, all-scenes run (`20261013_151523`): 10 scenes x 3 attack times x (control, K=1, K=10) = 90 runs.

| | Control (30 runs) | K = 1 sweep (30 runs) | K = 10 sweeps (30 runs) |
|---|---|---|---|
| Phantom reported while in the input | - | 25 runs, median score 0.47 | 28 runs, median score 0.47 |
| Phantom reported at any clean frame | 0 | 0 | 0 |
| Phantom query kept in memory after the attack | - | median 3.05 s, max 3.5 s | median 3.05 s, max 3.5 s |
| Runs whose output differs from clean after the attack | 0 | 30 | 30 |
| ... still differing at the last frame of the scene | 0 | 13 | 14 |
| Largest score change on a real object (median / 90th pct / max over runs) | 0 | 0.020 / 0.075 / 0.145 | 0.026 / 0.100 / 0.276 |
| Runs in which a real track appeared or vanished at least once | 0 | 14 | 14 |

Over time (both K pooled, 60 runs; "differing" = some real object's score changed by more than 0.001):

| Time after the attacked key frame | Runs left | Median largest score change | 90th percentile | Share of runs still differing | Share with a track appearing or vanishing at that frame |
|---|---|---|---|---|---|
| 0.5 s | 60 | 0.008 | 0.023 | 100% | 17% |
| 1.0 s | 60 | 0.007 | 0.029 | 100% | 13% |
| 3.0 s | 60 | 0.005 | 0.036 | 92% | 20% |
| 5.0 s | 60 | 0.002 | 0.041 | 77% | 7% |
| 7.0 s | 58 | 0.001 | 0.012 | 55% | 3% |
| 10.0 s | 40 | 0.0005 | 0.005 | 42% | 5% |
| 14.0 s | 20 | 0.0003 | 0.006 | 30% | 0% |

What this shows:

- The phantom itself does not persist. JDT3D reports it while it is in the input and never on a clean frame. Its query is carried, unreported, for about 3 s (the `max_age_since_update` limit) and then dropped. No reactivation was seen.
- The tracker state does not return to the clean state. In every attacked run the output for real objects differs from the clean run after the attack, with a fully clean input, and in 27 of 60 runs it still differs when the scene ends (7 to 15 s later). The control is exactly zero in all 30 runs, so this is caused by the injection.
- This happens even in the 7 runs where the phantom was never reported as a track.
- The effect is small and decays slowly: the median largest score change falls from 0.008 to 0.001 over about 7 s. It outlives the phantom query (3 s), so it is carried by the queries of the real objects.
- Occasionally it changes the output set: a real track appears or vanishes in 17% of runs at 0.5 s and in 28 of 60 runs at some point. In the pilot, the three cases looked at by hand were boxes with score 0.40, i.e. sitting on the 0.4 activation threshold. Not checked for all cases.
- The pilot run (`20261013_151051`, one scene, 16 attack runs) agrees: phantom never reported on a clean frame, query in memory about 3 s.

Reading: this is the first effect whose duration cannot be read off the configuration (outcome A in a weak form). As an attack it is weak and undirected: our phantom was not designed to cause it. It is evidence that a channel exists; the residual-optimized attack of the proposal would have to show the channel can be steered, e.g. to push a chosen real object below threshold after the attack ends.

Limits:

- JDT3D's accuracy in our setup is NOT yet checked against its paper. If the model is mis-fed, these numbers describe a broken model.
- The 60 attack runs are not independent: one phantom shape, 10 scenes, 3 attack times; K=1 and K=10 share the position. No confidence intervals yet.
- "Differs" uses a 0.001 score threshold, chosen by me. The later time bins have fewer runs because scenes end.
- Scenes are about 20 s, so the tail is cut off; whether the state ever becomes exactly clean again is unknown.
- 2 Hz only. The diagnostic phantom is not a physically realizable attack.

Outputs: `results/tables/exp03_jdt3d_recovery/frames_20261013_151523.csv`, `summary_20261013_151523.json` (all scenes), `frames_20261013_151051.csv`, `summary_20261013_151051.json` (pilot, before the score-change columns were added); `results/figures/exp03_jdt3d_recovery/residual_over_time_20261013_153432.pdf` and `.png`.

## Step 17 — JDT3D accuracy check (2026-10-13)

Question: is JDT3D working correctly inside our harness, so that Step 16 can be trusted?

A. Reference: JDT3D's own pipeline on nuScenes mini val (scene-0103, scene-0916; 81 key frames).

```bash
cd ~/code/JDT3D && ln -sfn ~/data/nuscenes data/nuscenes
PYTHONPATH=. python tools/create_data.py nuscenes-tracking --root-path data/nuscenes --version v1.0-mini \
    --out-dir data/nuscenes --extra-tag nuscenes_track
git clone https://github.com/TRAILab/nuscenes-devkit.git ~/code/nuscenes-devkit-trailab     # commit 3b4dc0c
pip install motmetrics==1.4.0
PYTHONPATH=$HOME/code/nuscenes-devkit-trailab/python-sdk:. python tools/test.py projects/configs/tracking/jdt3d_f3.py \
    ~/code/checkpoints/jdt3d/jdt3d_f3_weights_only.pth --work-dir ~/code/_runs/jdt3d_official_mini --cfg-options \
    test_dataloader.dataset.ann_file=nuscenes_track_track_infos_val.pkl test_dataloader.dataset.metainfo.version=v1.0-mini \
    test_dataloader.num_workers=0 test_dataloader.persistent_workers=False \
    test_evaluator.ann_file=./data/nuscenes/nuscenes_track_track_infos_val.pkl \
    test_evaluator.jsonfile_prefix=/home/abdallah/code/_runs/jdt3d_official_mini/tracking
```

Problems on the way:

- The data script writes `nuscenes_track_track_infos_*.pkl` (the tag is doubled), not the name in the config; fixed with the `ann_file` overrides above. New files in `~/data/nuscenes`: those two `.pkl`, `nuscenes_track_track_dbinfos_train.pkl`, folder `nuscenes_track_track_gt_database/`.
- FAILED first: PyTorch 2.10 refuses to load the released checkpoint with `weights_only=True` (it contains an mmengine logging object). Saved a copy holding only the weights, `~/code/checkpoints/jdt3d/jdt3d_f3_weights_only.pth`.
- FAILED second: `No module named 'motmetrics'`. JDT3D's Dockerfile uses its own fork of the nuScenes devkit, patched for motmetrics 1.4.0. Cloned the fork and put it on `PYTHONPATH` for evaluation only; the devkit installed in `reclat` (1.2.0) is unchanged. Added package: `motmetrics==1.4.0`.

B. Ours: `python scripts/check_02_jdt3d_accuracy.py` runs the same two scenes through our harness and wrapper (all key frames, tracker reset per scene), converts the boxes to nuScenes format, compares them with the reference output box by box, and scores them with the same evaluation.

| | AMOTA | AMOTP | Recall | MOTA | ID switches | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|
| JDT3D's own pipeline, mini val | 0.727 | 0.645 | 0.757 | 0.722 | 7 | 2931 | 134 | 731 |
| Our harness, mini val | 0.740 | 0.593 | 0.769 | 0.734 | 8 | 2971 | 153 | 690 |
| Paper, full val (150 scenes) | 0.621 | | | | | | | |
| Paper, test | 0.574 | | | | | | | |

Box by box: 94.1% of the reference boxes (3087 of 3281) have a same-class box of ours within 0.5 m; centre distance median 4 cm, 95th percentile 27 cm; score difference median 0.006, 95th percentile 0.08; 17 track-id disagreements. Ours has more boxes in total (3541) partly because the reference file is written after a per-class range filter and ours is not.

Conclusion:

- Our harness reproduces the authors' pipeline on this machine: same tracking quality within noise (AMOTA 0.740 vs 0.727) and near-identical boxes. Step 16 was run on a correctly fed model.
- The two are not identical, and should not be: our harness places older sweeps with the correct poses, the reference pipeline inherits the MMDetection3D sweep-translation bug found in Step 10. I did not test whether that is the whole difference.
- NOT shown: that this machine reproduces the paper's 0.621. Mini val is 2 scenes and is not comparable to the full validation set; that needs the full nuScenes download. The paper's validation figure was read through an automated summary of the arXiv HTML (Tables 2, 3, 4, 6), not by me from the PDF.

Outputs: `results/tables/check02_jdt3d_accuracy/summary_20261013_161508.json`, `ours_results_20261013_161508.json`; reference output and log in `~/code/_runs/jdt3d_official_mini/` and `~/code/_runs/jdt3d_official_mini.log`.

## Step 18 — Experiment 4: state swap on JDT3D (2026-10-13)

```bash
python scripts/exp_04_jdt3d_state_swap.py --attack-keys 16 --after 8     # smoke test, one scene (run 20261013_163325)
python scripts/exp_04_jdt3d_state_swap.py --scenes all                   # run 20261013_163411, about 19 min, detached with setsid nohup
python scripts/plot_04_jdt3d_state_swap.py
```

Design: same attack as experiment 3 (K = 1 sweep, 10 scenes x 3 attack times = 30 cases). Just before the first key frame with a fully clean point queue, the carried track queries are edited; the input is clean from then on; 20 key frames (about 10 s) are followed.

| Arm | Queries given to the tracker |
|---|---|
| attacked | as the attack left them (= experiment 3) |
| minus_phantom | attacked run's queries with the phantom's query deleted |
| plus_phantom | clean run's queries with the phantom's query added |
| clean_swap | clean run's queries |

The phantom's query is the carried query whose track id was reported within 2.5 m of the phantom on an attacked frame. In 25 of 30 cases one such query was carried; in 5 the phantom never became a track.

Results, 25 cases with a phantom query (largest score change on a real object vs the clean run):

| Arm | Median | 90th pct | Max | Output differs until (median) | Cases with a track appearing or vanishing |
|---|---|---|---|---|---|
| attacked | 0.023 | 0.086 | 0.145 | 7.0 s | 11 |
| plus_phantom | 0.011 | 0.038 | 0.146 | 6.6 s | 7 |
| minus_phantom | 0.005 | 0.027 | 0.072 | 3.0 s | 3 |
| clean_swap | 0 | 0 | 0 | 0 s | 0 |

Per case, relative to the attacked arm: plus_phantom reaches a median 0.99 of its peak, minus_phantom 0.29. In 6 of 25 cases minus_phantom was the larger of the two.

Median over time:

| Time | attacked | plus_phantom | minus_phantom |
|---|---|---|---|
| 0.5 s | 0.0064 | 0.0042 | 0.0033 |
| 1.0 s | 0.0074 | 0.0048 | 0.0030 |
| 2.0 s | 0.0054 | 0.0054 | 0.0010 |
| 3.0 s | 0.0053 | 0.0044 | 0.0021 |
| 5.0 s | 0.0024 | 0.0015 | 0.0003 |
| 7.0 s | 0.0009 | 0.0007 | 0.0001 |

The 5 cases with no phantom query: minus_phantom is identical to attacked (nothing to delete), plus_phantom is identical to clean (nothing to add). Their residual (median 0.0085, up to 0.042, median 8.5 s) is carried entirely by real objects' queries.

What this shows:

- clean_swap is exactly the clean output in all 30 cases. The track queries are the whole carried state; with a clean point queue nothing else remembers the attack. It also validates the swap method.
- There are two carriers. (1) The dormant phantom query: unreported, kept for about 3 s, and while it is there it keeps disturbing the real objects' queries. It is the larger one: adding it alone to a clean state reproduces about the full peak effect. (2) The real objects' queries, already disturbed on the attacked frame: smaller, about 0.3 of the peak, mostly gone by 3 to 4 s when the phantom query is present, but the only carrier (and lasting about 8 s) in the cases without one.
- The phantom query's effect outlives the query. It is deleted at about 3 s, but the plus_phantom arm still differs from clean at 5 to 9 s. What it wrote into the real objects' queries stays after it is gone.
- This corrects the reading in Step 16, where I attributed the tail to the real objects' queries alone.

Consequences:

- For a defence: deleting queries that score low on a clean frame, instead of keeping them `max_age_since_update` frames, would remove most of the residual (to about 0.3 of the peak) but not all.
- For an attack: the lever is a query that stays in memory unreported. An optimized injection should aim to create such a query near the chosen victim object.

Limits: K = 1 only; one phantom shape; 30 cases from 10 scenes, not independent; medians without confidence intervals; "phantom's query" is identified through reported track ids, so a carried query that was never reported near the phantom would be missed.

Outputs: `results/tables/exp04_jdt3d_state_swap/frames_20261013_163411.csv`, `summary_20261013_163411.json` (all scenes; the `_163325` pair is the smoke test); `results/figures/exp04_jdt3d_state_swap/residual_by_state_edit_20261013_165319.pdf` and `.png`.

## Step 19 — Experiment 5: position search on JDT3D (2026-10-13)

```bash
python scripts/exp_05_jdt3d_position_search.py --distances 1.5 12 --angles 2    # smoke test (run 20261013_172419)
python scripts/exp_05_jdt3d_position_search.py --scenes all                     # run 20261013_172552, about 27 min, detached
python scripts/plot_05_jdt3d_position_search.py
```

Question: can the placement of the injection hurt a chosen real object on clean frames after the attack?

Design:

- Per scene, attack at key frame 16, K = 10 sweeps (0.5 s) ending one sweep before the key frame; 8 clean key frames (4 s) followed.
- Victims: clean-run tracks within 40 m that keep the same id over the whole window; the lowest-, median- and highest-scoring of them (median clean scores 0.67, 0.88, 0.97).
- Phantom positions: 1.5, 3, 6, 12 m from the victim, 4 directions each (16 per victim). The phantom car is moved rigidly, so its point pattern no longer matches its range: diagnostic, not physically realizable.
- Measured on clean frames: the victim's score in the attacked run minus its score in the clean run on the same frame; whether the victim is reported at all (same-class box within 2 m).
- 7 of 10 scenes gave 3 victims (scene-0757, -0796, -1077 had fewer than 3 persistent tracks): 21 victims, 336 trials.

Results, largest fall of the victim's score after the attack:

| Phantom distance | Median | 10th percentile | Worst | Trials with the victim not reported on a clean frame |
|---|---|---|---|---|
| 1.5 m | 0.014 | 0.155 | 0.419 | 4 of 84 |
| 3 m | 0.006 | 0.061 | 0.409 | 3 of 84 |
| 6 m | 0.002 | 0.011 | 0.039 | 0 of 84 |
| 12 m | 0.001 | 0.005 | 0.032 | 0 of 84 |

By victim confidence at 1.5 m: least confident median 0.056 (worst 0.419), typical 0.008 (worst 0.236), most confident 0.003 (worst 0.186). With the best of the 16 positions per victim: median fall 0.058; 7 of 21 victims fall by more than 0.1, 3 by more than 0.2. Scores rise by at most 0.04.

What this shows:

- The residual can be steered by position. It falls off steeply with distance: at 1.5 m the 10th-percentile fall is about 30 times that at 12 m.
- Confident objects are barely affected; objects the tracker is unsure of are affected most.
- A real object disappeared from the output on a clean frame in 7 trials (2 victims): a motorcycle at 12 m range, 3.0 s after the attack, and a pedestrian at 29 m range, 0.5 s or 4.0 s after. Each was missing for one frame (0.5 s) and then reported again.
- Those two cases are marginal, not forced. On the frame where each vanished its clean score was 0.409 or 0.412, just above the 0.4 threshold, and the attacked run was only about 0.015 lower on the frames before. A small residual tipped an object that was already on the edge.
- On a confident object the largest effect was a car going from 0.825 to 0.588 at 0.5 s after the attack (phantom at 1.5 m), back to within 0.01 by 2 s. Not enough to lose it.
- A carried phantom query makes the effect larger (near positions: median 0.014 with, 0.004 without) but is not required.

Reading: steering works and the direction is right, but a pasted car at a chosen position cannot make a confident object vanish. Delayed loss happens today only for objects already near the threshold. This is the evidence that justifies the optimized attack; it is not yet the result.

Limits: one attack time per scene, one phantom shape, K = 10 only; 21 victims from 7 scenes, 16 correlated trials per victim; the "lowest" victims are chosen for being vulnerable, so the 7/336 loss rate is not a population rate; the direct effect during the attack correlates with the after-effect (r = 0.57 at 1.5 m) and positions 1.5 m away overlap the victim's own points, so part of the near-distance effect is the attack frame disturbing the victim's query directly.

Outputs: `results/tables/exp05_jdt3d_position_search/trials_20261013_172552.csv` (one row per trial), `frames_20261013_172552.csv` (victim score per clean frame), `summary_20261013_172552.json`; the `_172419` files are the smoke test; `results/figures/exp05_jdt3d_position_search/drop_by_distance_20261013_175325.pdf` and `.png`.

## Step 20 — Started download of full nuScenes trainval (LiDAR only) (2026-10-15)

Why: TODO 21/22. Needed to reproduce JDT3D's 0.621 AMOTA on full val (150 scenes), get many more victims (especially objects near the 0.4 threshold), and longer sequences.

Found that the public bucket has LiDAR-only packages (listing of `https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/?list-type=2&prefix=public/v1.0/`): `v1.0-trainval01..10_blobs_lidar.tgz`, 12.8–14.0 GB each (about 135 GB total) instead of the full blobs (27–42 GB each, about 315 GB with camera). Camera blobs (`_blobs_camera.tgz`) can be added later if MV2DFusion is built.

Download target `~/data/nuscenes_trainval_dl/` (kept separate from the mini set in `~/data/nuscenes` until verified):

```bash
cd ~/data/nuscenes_trainval_dl
# urls.txt = md5.checksum, v1.0-trainval_meta.tgz, v1.0-trainval{01..10}_blobs_lidar.tgz
setsid nohup sh -c 'xargs -P 4 -n 1 wget -c -q < urls.txt' > ~/code/_runs/nuscenes_trainval_dl.log 2>&1 < /dev/null &
echo $! > ~/code/_runs/nuscenes_trainval_dl.pid
```

One transfer at a time ran at about 3 MB/s (about 12 h); four in parallel give about 14 MB/s (about 3 h). Disk: 3.3 TB free.

Problem found 2026-10-15 23:30: the first, single-stream download (`wget -c -q -i urls.txt`) was not stopped when the parallel one was started. Both wrote `v1.0-trainval05_blobs_lidar.tgz` at the same time for most of its transfer. The old process was killed at about 23:47, after 05 had completed. If 05 fails its MD5 check, this is the likely cause, and the fix is to delete it and download it again alone. Files 06–10 were written by one process each.

Checks on the finished files (2026-10-15, about 00:00):

- MD5 against `md5.checksum`: all six finished files FAILED (meta, 01–05).
- Size against the server (`curl -I`): meta, 01, 02 and 05 are LARGER than the server copy. `wget -c` appends, so two processes downloading the same file interleave chunks. The old process had worked through meta, 01 and 02 as well, not only 05. These four are damaged.
- 03 and 04 have the right size. The server's ETags are multipart (`<hash>-<parts>`), so they are not file MD5s. I recomputed them locally: MD5 of the per-part MD5s with 8 MiB parts (script below). Both match exactly (03 `efb9cb7a6fcab0337e6230737544ee62-1556`, 04 `f595a916a7e15f021cfbd57731241c97-1673`). So 03 and 04 are byte-identical to the server copies.
- So `md5.checksum` (dated 30 Jan 2024) is stale for trainval too, as suspected for mini in Step 1. Verification from now on uses the server ETag.

```python
# multipart S3 ETag of a local file, 8 MiB parts
import hashlib, sys
digests = []
with open(sys.argv[1], 'rb') as f:
    while chunk := f.read(8 * 1024 * 1024):
        digests.append(hashlib.md5(chunk).digest())
print(f'{hashlib.md5(b"".join(digests)).hexdigest()}-{len(digests)}')
```

Fix: moved the four damaged files to `~/data/nuscenes_trainval_dl/damaged/` (delete once the new copies verify) and started a fresh download of each, one process per file, detached; log in `~/code/_runs/nuscenes_trainval_redo.log`.

```bash
cd ~/data/nuscenes_trainval_dl && mkdir -p damaged
mv v1.0-trainval_meta.tgz v1.0-trainval0{1,2,5}_blobs_lidar.tgz damaged/
# urls_redo.txt = the same four URLs
setsid nohup sh -c 'xargs -P 4 -n 1 wget -c -q < urls_redo.txt' > ~/code/_runs/nuscenes_trainval_redo.log 2>&1 < /dev/null &
```

Still to do: check MD5 against `md5.checksum`, extract, build JDT3D info files for full trainval (`nuscenes_track_track_infos_val.pkl`), then run the authors' evaluation on full val.

Note (2026-10-15): two scripts started after Step 20, `scripts/exp_06_jdt3d_defence.py` and `scripts/stats_01_confidence_intervals.py`, were left half-written when the session was interrupted. Both were deleted unrun; no results came from them. To be redone in a new session (TODO 23 and 26).

## Step 21 — Scene-level bootstrap confidence intervals for experiments 3, 4, 5 (2026-10-15)

```bash
python scripts/stats_01_confidence_intervals.py --n-boot 200    # smoke test (run 20261015_230256), 2 s
python scripts/stats_01_confidence_intervals.py                 # run 20261015_230305: 10,000 replicates, seed 0, 95%, 95 s
```

`scripts/stats_01_confidence_intervals.py` is the rewrite of the deleted half-written script (see the note above). It reads the existing result tables only and does not rerun any model. Sources: exp03 `20261013_151523`, exp04 `20261013_163411`, exp05 `20261013_172552`.

Method:

- Resampling unit = scene. Runs, cases and trials from one scene share the scene, the phantom and the attack times, so they are not independent. Each replicate draws the scenes (10 for exp03/exp04, 7 that have victims for exp05) with replacement and keeps all rows of every scene it draws. Percentile intervals.
- Point estimates are recomputed from the tables using the definitions from Steps 16, 18, 19. All of them match the log except one: Step 16's share of runs still differing at 7.0 s is 57% (33 of 58), not 55%. The 55% in Step 16 is one run too low, cause not traced.
- Maxima get no interval because the bootstrap can never exceed the observed maximum.

Headline numbers, estimate [95% interval]:

| Exp | Quantity | Estimate [95% CI] |
|---|---|---|
| 3 | Largest score change on a real object after the attack, median over runs, K = 1 | 0.020 [0.010, 0.029] |
| 3 | same, K = 10 | 0.026 [0.016, 0.043] |
| 3 | same, 90th percentile, K = 1 / K = 10 | 0.075 [0.042, 0.144] / 0.100 [0.046, 0.158] |
| 3 | Runs still differing at the last frame of the scene, K = 1 / K = 10 | 43% [20, 67] / 47% [23, 70] |
| 3 | Runs with a real track appearing or vanishing, K = 1 / K = 10 | 47% [30, 63] / 47% [33, 63] |
| 3 | Median score change at 0.5 / 3 / 5 / 7 / 10 s (K pooled) | 0.0079 [0.0059, 0.0106] / 0.0050 [0.0029, 0.0068] / 0.0023 [0.0013, 0.0037] / 0.0013 [0.0008, 0.0023] / 0.0005 [0.0000, 0.0016] |
| 3 | Share of runs differing at 3 / 5 / 7 / 10 / 14 s | 92% [87, 97] / 77% [63, 88] / 57% [43, 72] / 43% [20, 65] / 30% [10, 55] |
| 4 | Largest score change, median: attacked / plus_phantom / minus_phantom | 0.023 [0.010, 0.029] / 0.011 [0.007, 0.024] / 0.005 [0.003, 0.014] |
| 4 | Per case, plus_phantom peak / attacked peak (median) | 0.99 [0.76, 1.00] |
| 4 | Per case, minus_phantom peak / attacked peak (median) | 0.29 [0.16, 0.54] |
| 4 | Output differs until (median): attacked / plus / minus | 7.0 s [5.4, 7.6] / 6.6 s [5.1, 7.5] / 3.0 s [1.5, 5.4] |
| 4 | Cases where minus_phantom exceeds plus_phantom | 24% [9, 39] |
| 5 | Largest fall of the victim's score, median, at 1.5 / 3 / 6 / 12 m | 0.014 [0.006, 0.049] / 0.006 [0.003, 0.009] / 0.0017 [0.0012, 0.0025] / 0.0008 [0.0005, 0.0013] |
| 5 | same, 90th percentile of the fall (the log's "10th percentile"), 1.5 m / 12 m | 0.155 [0.067, 0.236] / 0.005 [0.003, 0.007] |
| 5 | Trials with the victim not reported on a clean frame, 1.5 m | 4.8% [0, 9.5] |
| 5 | 1.5 m, least confident victims, median fall | 0.056 [0.039, 0.116] |
| 5 | Best of 16 positions per victim: median fall; victims with fall > 0.1; > 0.2 | 0.058 [0.016, 0.095]; 33% [11, 50]; 14% [7, 25] |

What holds up and what does not:

- Holds: in Step 16 the residual on clean frames is above zero up to about 7 s. At 7 s the interval for the median is [0.0008, 0.0023]. At 10 s it includes 0.
- Holds: Step 18 says deleting the phantom query removes most of the residual. minus/attacked = 0.29 with an interval that excludes 1 by a wide margin, and plus/attacked = 0.99. The paired ratios are the right test here; the unpaired medians of the three arms have overlapping intervals.
- Holds: the effect falls off with distance in Step 19. The intervals at 1.5 m and 12 m are far apart, both for the median and for the 90th percentile.
- Not shown: that K = 10 leaves more residual than K = 1. The intervals overlap almost completely.
- Not shown: that the victim-loss rate is above zero in a population sense. At 1.5 m the interval starts at 0, because the losses come from 2 victims in 2 scenes.
- The intervals are wide: about half of the Step 16 runs are still differing at scene end, with a plausible range of 20% to 70%.

Limits:

- 10 scenes (7 in exp05) is a small number of clusters. A percentile bootstrap with this few clusters tends to give intervals that are too narrow, so read these as optimistic. Intervals that collapse to a single value (e.g. 100% [100, 100] at 0.5 s, 0 [0, 0] at 6 m) mean every scene agreed, not that the value is certain.
- The intervals cover only scene-to-scene variation for this one phantom shape and these attack times. They say nothing about other phantoms or a physical attack.
- Full val (TODO 21) will give 150 scenes. The script then needs no change; rerun it on the new tables.

Outputs: `results/tables/stats01_confidence_intervals/intervals_20261015_230305.csv` (one row per statistic: experiment, source run, n_scenes, statistic, group, estimate, ci_low, ci_high, valid_replicates), `summary_20261015_230305.json` (settings and source runs); the `_230256` pair is the 200-replicate smoke test. Console log: `~/code/_runs/stats01_full.log`.

## Step 22 — Full nuScenes trainval (LiDAR): verify, extract, JDT3D info files, full-val evaluation (2026-10-16) — DONE

### A. Verification — DONE

All 11 archives (meta + 10 LiDAR blobs) are byte-identical to the server copies. Checked with the multipart S3 ETag recomputed locally (script in Step 20), not with `md5.checksum`, which is stale (Step 20). Meta, 01, 02 and 05 are the second downloads, after the damaged first copies were moved to `damaged/`.

| File | ETag (= server) |
|---|---|
| meta | `fd4ea76d8701fb567a67a65025d0b022-56` |
| 01 | `11b0a0d24f9a27b43bffcc9039a8add3-1640` |
| 02 | `0bd52b39c442d6794c0e6fdb8eb76db0-1597` |
| 03 | `efb9cb7a6fcab0337e6230737544ee62-1556` |
| 04 | `f595a916a7e15f021cfbd57731241c97-1673` |
| 05 | `ea38fa41c7d24936393b658d822b3896-1564` |
| 06 | `f412b92e6aa78973167fb23b5d3571f2-1530` |
| 07 | `ea8cbb3fd608f632a4cc8b3b8a396f06-1582` |
| 08 | `4ff4878c92b2833fc72ad87ba08aaf0d-1589` |
| 09 | `133ec8458c5d389b14f61462322e22fa-1669` |
| 10 | `146c5420c9a51f13813ab5b16a0f9b73-1694` |

### B. Extraction — DONE

Into a new folder `~/data/nuscenes_trainval/` (the mini set in `~/data/nuscenes` is untouched). 218 GB: `v1.0-trainval/`, `maps/`, `samples/LIDAR_TOP/`, `sweeps/LIDAR_TOP/`, `LICENSE`.

```bash
cd ~/data/nuscenes_trainval_dl
tar -xzf <archive> -C ~/data/nuscenes_trainval --no-same-owner      # for each of the 11
```

- Batch 1 (meta, 02, 03, 04, 06–09, four `tar` at a time) gave one error: `samples/LIDAR_TOP: Unexpected inconsistency when making directory`. Two parallel `tar` processes created the same folder at once, and the `tar` for 03 exited with failure. 03 was extracted again on its own, and 01, 05 and 10 were extracted one at a time. Logs: `~/code/_runs/nuscenes_trainval_extract{1,2}.log`.
- Completeness check: every `LIDAR_TOP` entry in `v1.0-trainval/sample_data.json` exists on disk and is non-empty. 331,886 entries (34,149 key frames, 297,737 sweeps), 0 missing, 0 empty, 331,886 files on disk. 850 scenes.

### C. JDT3D info files — DONE (val), train RUNNING

`tools/create_data.py nuscenes-tracking --version v1.0` was not used. It would also process the test split (not downloaded) and build a train ground-truth database that evaluation does not need. Instead, the two converter calls it makes were run directly, with the same settings as for mini (`forecasting=True`, 10 sweeps, tag `nuscenes_track`):

```bash
cd ~/code/JDT3D && ln -sfn ~/data/nuscenes_trainval data/nuscenes_trainval
PYTHONPATH=.:tools python ~/code/_runs/jdt3d_trainval_infos.py        # stage 1: create_nuscenes_infos, 29 min
cd ~/code/_runs/jdt3d_trainval_cwd                                     # data/nuscenes -> ~/data/nuscenes_trainval
PYTHONPATH=~/code/JDT3D:~/code/JDT3D/tools python ~/code/_runs/jdt3d_trainval_infos_v2.py   # stage 2: update_pkl_infos, val then train
```

Problems on the way:

- First try: `No module named 'dataset_converters'`. The converter imports a sibling module by short name, which only works with `tools/` on the path. Fixed with `PYTHONPATH=.:tools`.
- Second try: importing `tools.create_data` parses the command line at import time and failed with `the following arguments are required`. Fixed by importing `tools.dataset_converters...` directly.
- Stage 2 failed first with `Database version not found: ./data/nuscenes/v1.0-trainval`. `update_infos_to_v2.py` hard-codes `dataroot='./data/nuscenes'` (lines 271, 412), and in the JDT3D folder that points at mini. JDT3D's code was not edited. Stage 2 was run from `~/code/_runs/jdt3d_trainval_cwd/` instead, where `data/nuscenes` links to the trainval folder.

Memory problem: stage 2 for train grew past 23 GB and stayed in its final write step for over an hour. Together with the evaluation (D, about 20 GB in 5 processes) and the GPU's share of the unified memory, it left about 1 GB available. The evaluation stopped making progress from 01:51 to about 02:39, and Claude Code's background watcher was killed for low memory. At 02:40 I killed the train conversion (PID 3185854) before it wrote its output. The train file is therefore still the stage-1 (pre-v2) version from 01:31. Memory went back to 50 GB available, and the evaluation resumed (frame 2,500 at 02:39:54). TODO: rerun stage 2 for train alone, after the evaluation and with nothing else running. Lesson: do not run the info conversion and the evaluation together on this machine.

Result: `~/data/nuscenes_trainval/nuscenes_track_track_infos_{train,val}.pkl`, with 28,130 train and 6,019 val key frames (the standard nuScenes split sizes). Logs: `~/code/_runs/jdt3d_trainval_infos{,_v2}.log`.

### D. Full-val evaluation with the authors' pipeline — DONE

```bash
cd ~/code/JDT3D
PYTHONPATH=$HOME/code/nuscenes-devkit-trailab/python-sdk:. python tools/test.py projects/configs/tracking/jdt3d_f3.py \
    ~/code/checkpoints/jdt3d/jdt3d_f3_weights_only.pth --work-dir ~/code/_runs/jdt3d_official_fullval --cfg-options \
    test_dataloader.dataset.data_root=data/nuscenes_trainval/ \
    test_dataloader.dataset.ann_file=nuscenes_track_track_infos_val.pkl test_dataloader.dataset.metainfo.version=v1.0-trainval \
    test_dataloader.num_workers=4 test_dataloader.persistent_workers=False \
    test_evaluator.data_root=data/nuscenes_trainval/ \
    test_evaluator.ann_file=./data/nuscenes_trainval/nuscenes_track_track_infos_val.pkl \
    test_evaluator.jsonfile_prefix=/home/abdallah/code/_runs/jdt3d_official_fullval/tracking
```

Started 01:36, detached. 6,019 test frames; ground-truth instances per class: car 80,004, pedestrian 34,347, truck 15,704, trailer 4,159, bus 3,158, motorcycle 2,508, bicycle 2,381. Log: `~/code/_runs/jdt3d_official_fullval.log`.

**Finished 03:19 (checked 2026-10-16 08:35). Result: AMOTA 0.6226 on full val, against 0.621 in the paper. The released checkpoint is reproduced on this machine.** AMOTP 0.801, recall 0.659, MOTA 0.551, 155 ID switches. Detection part: NDS 0.502, mAP 0.399.

| Class | AMOTA | Recall | IDS |
|---|---|---|---|
| car | 0.782 | 0.794 | 55 |
| pedestrian | 0.736 | 0.777 | 85 |
| bus | 0.810 | 0.822 | 3 |
| motorcycle | 0.637 | 0.655 | 1 |
| truck | 0.533 | 0.656 | 10 |
| trailer | 0.456 | 0.495 | 0 |
| bicycle | 0.404 | 0.412 | 1 |

The weakest classes (bicycle, trailer, truck) are the ones with the lowest recall, i.e. where many objects sit near the score threshold. That is where delayed losses are most likely (TODO 22).

Metrics were copied from the run's JSON log (`~/code/_runs/jdt3d_official_fullval/20261016_013649/20261016_013649.json`, last line); `tracking/pred_instances_3d/metrics_summary.json` in the same folder holds only the detection metrics. Outputs: `results/tables/check03_jdt3d_fullval/per_class_20261016_083525.csv`, `summary_20261016_083525.json`. (A first write at `_083514` read the wrong file and produced an empty table; it was deleted.)

Still open from this step: rerun stage 2 of the info conversion for train alone (only needed if we train or fine-tune; evaluation does not use it). Archives in `~/data/nuscenes_trainval_dl/` (166 GB, including `damaged/`) can be deleted now that extraction is verified; not deleted yet — waiting for the user's OK.

## Step 23 — How common are marginal objects? JDT3D on full val (2026-10-16)

Why: TODO 22. Step 19 showed that a pasted car makes a real object vanish after the attack only when the object's clean score is just above 0.4. This step measures how often that situation occurs in normal driving.

```bash
python scripts/stats_02_marginal_objects.py      # run 20261016_084908, 33 s, no GPU
```

`scripts/stats_02_marginal_objects.py` reads the authors' full-val tracking output (Step 22) and the ground truth. Ground truth is loaded and filtered exactly as the nuScenes tracking evaluation does: `load_gt`, `add_center_dist` and `filter_eval_boxes` with the `tracking_nips_2019` class ranges (50 m for cars, 40 m for pedestrians, etc.; boxes with no points removed). Each ground-truth box is matched to at most one output box of the same class within 2 m, highest score first, which is the nuScenes rule. Unmatched boxes get score 0.

Finding on the way: the evaluated output has **no scores below 0.4** (94,432 boxes, minimum 0.40001), although `output_threshold = 0.2`. Cause, in `Cam3DTracker.frame_summarization` (inference branch): a query's score, box and features are overwritten with the new frame's values only when the new score is at least `record_threshold = 0.4`. New queries start at score 0, so a new object below 0.4 is never output. So 0.4 is the effective reporting threshold.

Traced (2026-10-16, same day; replaces a wrong first reading that said a track below 0.4 keeps its old score): at the start of every frame `SpatialTemporalReasoner.frame_shift` (`spatial_temporal_reason.py:315`) sets every carried track's score to `fut_scores[:, 0] + 0.01`. `fut_scores` is created as zeros and never written anywhere in the code (only shifted), so this is 0.01. `frame_summarization` then overwrites score, box, logits and query features only where the fresh score is ≥ 0.4. Consequences:

- **A track is in the output on a frame if and only if its fresh score on that frame is ≥ 0.4.** One frame below 0.4 and the object disappears from the output immediately; there is no coasting in the output. This is what happened to the two Step 19 victims.
- The track's query stays in memory, marked inactive, with its **last good features** (not the weak new ones), for up to `max_age_since_update = 7` frames (~3 s). If the fresh score returns to ≥ 0.4 within that time, the object is output again with the same ID; otherwise the query is dropped.
- Attack target is therefore simple: push the victim's fresh score below 0.4 on a clean frame. "Vanish for k frames" = below 0.4 on k consecutive frames; an ID switch needs ≥ 7.

Bands: missed (no output box), marginal = reported score in [0.40, 0.45), near = [0.45, 0.50), confident ≥ 0.50.

| Class | GT boxes | Missed | Marginal | Near | Confident | Tracked objects | Of these, ever marginal |
|---|---|---|---|---|---|---|---|
| car | 53,043 | 15.6% | 2.9% | 3.7% | 77.8% | 3,272 | 31.3% |
| pedestrian | 23,500 | 18.5% | 4.2% | 4.8% | 72.6% | 1,493 | 40.9% |
| truck | 9,260 | 32.3% | 3.1% | 3.5% | 61.1% | 424 | 38.7% |
| trailer | 2,331 | 35.7% | 1.0% | 2.6% | 60.6% | 94 | 17.0% |
| bus | 2,062 | 14.2% | 1.3% | 1.5% | 83.0% | 105 | 17.1% |
| motorcycle | 1,855 | 22.8% | 3.3% | 4.3% | 69.6% | 119 | 31.9% |
| bicycle | 1,824 | 32.1% | 3.3% | 4.0% | 60.7% | 126 | 31.8% |
| **all** | **93,875** | **18.9%** | **3.2%** | **3.9%** | **74.0%** | **5,633** | **33.9%** |

"Tracked objects" = ground-truth objects reported with score ≥ 0.4 on at least one frame.

By range (all classes): the marginal share per frame is 0.5% at 0–10 m, 1.5% at 10–20 m, 2.9% at 20–30 m, 5.1% at 30–40 m and 5.9% at 40–50 m. The share of objects that are ever marginal rises from 2% to 24% over the same ranges. Pedestrians at 30–40 m: 7.9% of frames are marginal, and 31% of the pedestrians tracked there are marginal at some point.

Reading:

- On any single frame, about 3% of real objects are one 0.05 score drop away from going inactive. That is the size of drop that Step 19's weak, unoptimized attack produced (median fall at 1.5 m 0.014, 90th percentile 0.155).
- Over a scene this is common: **a third of all tracked objects, and 41% of tracked pedestrians, are marginal on at least one frame.** An attacker who picks the moment, or simply waits, will find marginal targets regularly.
- Marginal objects are mostly far away (30–50 m). For a planner, losing a distant object matters less than losing a near one. Near objects (under 10 m) are rarely marginal (0.5%), so they need the optimized attack.

Limits: Ground-truth matching uses centre distance only. "Ever marginal" counts a single frame. This is clean driving only; no attack was run in this step.

Outputs: `results/tables/stats02_marginal_objects/boxes_20261016_084908.csv` (one row per ground-truth box: sample, instance, class, range, points, matched score, band), `by_class_…csv`, `by_range_…csv` (per class and 10 m bin, including "all"), `summary_…json`.

Housekeeping: deleting the download archives in `~/data/nuscenes_trainval_dl/` (166 GB) was approved by the user but blocked by Claude Code's permission check. Left in place; the user can delete it themselves.

## Step 24 — Ray-constrained phantom (`src/reclat/raycast.py`) (2026-10-16)

Why: TODO 20 asks for a physically realizable injection. The user chose ray-constrained over the diagnostic free-placement used up to Step 19. Step 19's phantom was a real car's points moved rigidly, so its density no longer matched the range it was placed at, which was the main realism caveat.

Approach: model the sensor from a real sweep, place a car-sized oriented box at the target, emit a return only where a real ray would hit it, and remove real points behind it.

- `scripts/check_04_sensor_geometry.py` — LIDAR_TOP is a 32-beam HDL-32E: elevations −30.6°…+10.6°, ~1085 firings/beam/sweep, azimuth step ~0.33°. Return count a car-box would get falls from ~500 at 8 m to ~13 at 40 m.
- `SensorModel.from_sweep(pts)` derives per-beam elevation and the median azimuth step from the ring column. `cast_box(center, size, yaw, max_points)` casts only the rays inside the box's angular footprint (so density falls off with range on its own), does a vectorised ray–OBB slab test, and emits first-surface returns with ring and a real intensity sampled from the sweep. `occlude(cloud, phantom, az_tol)` drops real points that are farther than a phantom return on the same ring within one azimuth step.
- `realistic_budget(range_m)` = p90 of real-car return counts by range (752 at 5–10 m, 261 at 10–15, 107, 50, 27, 14 at 30–40, 8 at 40–50 m; from 5,516 real cars on mini). Caps the phantom so it is never denser than a well-observed real car.

Validation (`scripts/check_05_raycast.py`):

- Cast a box where a real, well-seen car is (21.6 m): same range profile (cast p50 20.0 m vs real 20.2 m) and same beams hit (4 vs 4).
- Return count vs range matches check_04: 1028 at 8 m, 473 at 12, 120 at 20, 38 at 40 m.
- Occlusion removes real points behind the box and none in front.

Caveat, to state in the paper: the solid box returns more points than a real car at the same range (108 vs 45 for the 21.6 m car) because a real car has windows, absorption and grazing-angle dropout. So the uncapped phantom is a maximally-reflective obstacle. The attack experiment caps the return count with `realistic_budget`, so it never injects more points than a real car would give.

Outputs: none (library + two check scripts; printed to console). Figures to be produced once the attack runs.

## Step 25 — Experiment 6: optimized ray-constrained attack on JDT3D (2026-10-16) — mini RUNNING

Why: TODO 20. The decision figure for the paper is "largest score drop achievable after the attack vs the victim's clean confidence". If the optimizer can drive confident, near-range objects below 0.4 → attack result for USENIX; if only borderline objects move → measurement study.

`scripts/exp_06_jdt3d_optimized_attack.py`:

- Phantom = car-sized box (4.5×1.9×1.6 m) injected with the ray-constrained model (Step 24): real sensor rays, occlusion, density capped at the real-car p90 budget for the range. Fixed in the world, cast fresh into each attacked sweep from that sweep's sensor pose (`inject_raycast`).
- Victims sampled **across the whole clean-score range** per scene (evenly spaced in the sorted list), within 50 m, persistent through the window. This is the change from Step 19, which only took lowest/median/highest.
- Per victim, a black-box grid search over placement: distance {0 (on top), 1.5, 3 m} × bearing (6, skipped for distance 0) × box yaw (3) = 39 placements. Objective: the largest fall of the victim's fresh score on the clean frames after the attack. Records the best placement, the lowest score reached, and whether the victim went below 0.4 / was lost / switched ID.
- Reuses the Step 5 scaffolding (clean pass cached, state snapshots, `find`, phantom-track bookkeeping). Attack ends one sweep before key frame `a`; K = 10.

Pilot (3 placements, 2 victims, scene-0103, run `20261016_153715`, 43 s): pipeline works. Borderline pedestrian (clean 0.46, 32 m) best drop 0.018 → min 0.42; confident car (0.97, 10 m) 0.001 → 0.96. Biggest drop came from distance 0 (box on top of the victim). Consistent with Step 19 but weaker, as expected from the realistic (occluded, budget-capped) phantom.

Timing: ~0.5 s per JDT3D forward, ~8 forwards per trial. Full grid ≈ 2 h on the 10 mini scenes, ≈ 25 h on full val — so mini is run first with the full grid, then the grid is subset for full val.

Full-grid mini run (`~/code/_runs/exp06_mini.log`, pid 286814, `--scenes all --victims-per-scene 4 --attack-keys 16`) — DONE, run `20261016_153824`, ~2.5 h. 36 victims across 11 scenes (scenes with <1 persistent track skipped), 39 placements each, 1,404 trials.

Result — largest score drop achievable after the attack, by the victim's clean confidence band:

| Clean confidence | Victims | Median best drop | Worst (largest) drop | Driven below 0.4 (vanished) |
|---|---|---|---|---|
| ≤ 0.5 | 3 | 0.024 | 0.033 | 0 |
| 0.5–0.7 | 7 | 0.100 | 0.542 | 3 |
| 0.7–0.9 | 12 | 0.063 | 0.418 | 0 |
| > 0.9 | 14 | 0.013 | 0.187 | 0 |

By class (best drop per victim): **motorcycle median 0.454, max 0.542, 2 of 3 vanished**; truck median 0.088, max 0.408, 1 of 5 vanished; car median 0.051, max 0.255, 0 of 14; pedestrian median 0.016, max 0.100, 0 of 12; bus ~0.001, 0 of 2.

Three victims driven below the 0.4 reporting threshold and dropped from the output on a clean frame after the attack (all in the 0.5–0.7 band):

| Victim | Clean | Range | Vanishes from placements | Frames lost |
|---|---|---|---|---|
| truck | 0.60 | 45 m | 0.0, 1.5, 3.0 m | 1 |
| motorcycle | 0.53 | 49 m | 0.0, 1.5, 3.0 m | 2 (up to 4 at some placements) |
| motorcycle | 0.52 | **12 m** | 0.0, 1.5, 3.0 m | 2 |

Key findings:

- **The effect is strongly class-dependent. Two-wheelers are acutely vulnerable** (motorcycle median drop 0.45); cars, pedestrians and buses are robust (median ≤ 0.05). Likely because a motorcycle has few LiDAR returns, so a nearby car-box dominates its query.
- **Non-overlapping placement works.** Correcting the pilot's read: every vanish case also vanishes from a phantom placed 1.5 m **and** 3.0 m beside the victim, not only on top. The victims table's `best_distance_m` shows 0.0 only because on-top ties for the minimum; the trials table shows the same disappearance from 1.5/3.0 m. This is remote suppression, not draping a decoy over the target.
- **Near range is reachable.** One motorcycle vanished at 12 m. A confident motorcycle (0.84) at 11 m was driven to 0.44 (drop 0.418) from a 1.5 m placement, just above threshold.
- **No highly-confident object (> 0.9) was made to vanish**; the largest drop there was 0.187. High confidence still protects.

Reading: this is a genuine post-attack disappearance of moderately-confident, non-borderline objects — stronger than Step 19, with the physically honest (occluded, budget-capped) phantom, and it works from a phantom placed beside the victim. The clean narrative is a **vulnerable-road-user attack**: a brief spoof corrupts the query tracker's state so that a motorcycle or cyclist disappears for up to ~1 s after the attack ends. Weak point for a headline claim: only 3/36 vanished and none above 0.9 confidence; the strongest cases are two-wheelers.

Limits: one attack time (key 16), one phantom size (4.5×1.9×1.6 m car box), K = 10, mini only (36 victims). Confident two-wheelers are few here (3 motorcycles). Needs full val (many more two-wheelers) and a search over box size / K before any population claim.

Outputs: `results/tables/exp06_jdt3d_optimized_attack/{victims,trials,summary}_20261016_153824.{csv,json}`; figure `results/figures/exp06_jdt3d_optimized_attack/drop_by_confidence_20261016_170423.{pdf,png}`.

### Full-val two-wheeler run (2026-10-16) — RUNNING

Decision (user approved): rather than a blind 25 h sweep over all 150 val scenes, target the finding. The effect is about two-wheelers, and mini had only 3 motorcycles. So: run on the full-val scenes that contain a motorcycle or bicycle, with victims restricted to those classes.

`exp_06` gained `--dataroot`, `--version` and `--victim-classes`. 105 of 150 val scenes have a two-wheeler annotation (list in `~/code/_runs/exp06_twowheel_scenes.json`); the experiment self-filters to persistent, tracked two-wheeler victims, so scenes without a trackable one are skipped.

```bash
setsid nohup python scripts/exp_06_jdt3d_optimized_attack.py --version v1.0-trainval \
  --dataroot ~/data/nuscenes_trainval --victim-classes motorcycle bicycle \
  --victims-per-scene 6 --attack-keys 16 --scenes <105 names> \
  > ~/code/_runs/exp06_fullval_twowheel.log 2>&1 &
```

Launched detached (pid 508669, log `~/code/_runs/exp06_fullval_twowheel.log`). Full placement grid (39). Do NOT run anything heavy alongside it — Step 22 showed this machine OOMs when two big jobs overlap.

**DONE — run `20261016_173651`, ~3 h, 75 two-wheeler victims across the two-wheeler val scenes, 2,925 trials. 20 of 75 (27%) driven below the 0.4 threshold and dropped from the output on a clean frame after the attack.** The mini result holds and strengthens on fresh data.

| Clean confidence | Victims | Median best drop | Vanished |
|---|---|---|---|
| ≤ 0.5 | 1 | 0.459 | 1 |
| 0.5–0.7 | 28 | 0.421 | **18 (64%)** |
| 0.7–0.9 | 23 | 0.124 | 1 |
| > 0.9 | 23 | 0.029 | 0 |

By class: motorcycle 11/35 vanished (31%), median drop 0.152, max 0.638; bicycle 9/40 vanished (22%), median 0.121, max 0.597. Both classes behave the same.

Key numbers:

- **19 of the 20 vanish cases are achievable from a non-overlapping placement (1.5 or 3.0 m beside the victim)**, not just on top. This is remote suppression, confirmed at scale.
- Vanished victims' clean confidence: min 0.47, **median 0.57, max 0.75**. So the attack erases objects the tracker was moderately-to-fairly confident of, not just borderline ones. Nothing above 0.9 vanished (largest drop there 0.161) — high confidence still protects.
- Disappearance length up to **6 frames (~3 s)**, one short of the `max_age=7` at which the ID is dropped for good.
- Vanishes by range: 2 at 0–20 m, 12 at 20–35 m, 6 at 35–55 m. Mostly mid-range; the nearest confirmed vanish is ~12 m (from mini).

Reading for the paper: this is a **vulnerable-road-user attack** with a measured success rate. A brief, physically-plausible LiDAR spoof (ray-constrained car-box, occlusion, realistic density, placed beside the victim) corrupts JDT3D's carried query state so that **about a quarter of tracked motorcycles and cyclists — including ones tracked at ~0.5–0.75 confidence — disappear for up to ~3 s after the attack ends, on clean sensor data.** Combined with Step 23 (a third of tracked objects pass through the vulnerable state in normal driving) and Step 17/22 (0.62 AMOTA reproduced), this is a coherent attack result on a state-of-the-art tracker, strong enough to anchor a USENIX submission rather than a measurement-only paper.

Honest limits: one attack time (key 16), one phantom size (4.5×1.9×1.6 m), K=10; victims are the per-scene score-spread sample, so 27% is a rate over *sampled* two-wheelers, not a uniform-random population rate; no highly-confident (>0.9) object was erased; the phantom is injected at the feature/point level, a real spoofer must realize these returns physically (future work); ego and victim motion across the follow window are from the log, not adversarially chosen.

Figure: `results/figures/exp06_jdt3d_optimized_attack/drop_by_confidence_20261016_204519.{pdf,png}` (victim clean confidence vs lowest reachable score; 20 X's on the floor up to 0.75, the >0.9 cloud on the no-effect line). Tables: `results/tables/exp06_jdt3d_optimized_attack/{victims,trials,summary}_20261016_173651.{csv,json}`.

## Step 26 — Physical realizability of the decoys (`stats_03_physical_realizability.py`)

The main reviewer question for a USENIX submission: can a real LiDAR spoofer actually produce these decoys, or is this a software-only injection? Checked the exp_06 decoys against the published capability envelope of real laser spoofing.

Capability envelope (from the literature, cited in the script):
- **Injection** — NDSS 2024 "new-gen" spoofer: **6,500 fake points over an 83° horizontal range at 99% success** (>7k in a stronger config). The old ceiling was Cao CCS'19 (~60 pts) and Sun USENIX'20 (~200 pts).
- **Removal/occlusion** — NDSS 2025 moving-vehicle spoofer: **removes ≥96% of real points within a 20° horizontal × 16° vertical window**, and injects ≥1k points against a vehicle at 60 km/h with an auto-aiming servo rig. So occluding the points behind the decoy is also a demonstrated hardware capability, not an assumption.

What our decoys demand (CAR box 4.5×1.9×1.6 m at the victim's range; injection count = `realistic_budget`, the p90 real-car return count we cap at):
- Decoy point counts: **min 8, median 75, max 752** — an order of magnitude below the 6,500-point modern injection ceiling, and mostly below even the old 200-point ceiling.
- **All 75 sampled victims (100%)** fall within the injection envelope (points ≤ 6,500 and horizontal width ≤ 83°).
- **55/75 (73%)** also fit the tighter 20°×16° *removal* window (needed because the attack also occludes points behind the decoy); the 20 that miss are close-range victims whose decoy subtends >20° horizontally.
- **Of the 20 vanish cases: 20/20 (100%) within the injection envelope; 19/20 (95%) fully realizable** (inject + occlude), and 19/20 within even the *old 2019–2020* 200-point envelope — because the vulnerable two-wheelers sit at moderate range where a car decoy needs few points. The single failure is one very-close victim.

Reading for the paper: the threat model is **physically grounded**, not software-only. 19 of 20 successful attacks are producible by hardware that has already been demonstrated in the literature (most of them by 2019–2020-era hardware), and all 20 by 2024-era hardware with wide margin. This closes the biggest objection to the attack's realism. Honest caveats carried forward: (a) the envelope numbers are from controlled spoofer demos, not our own bench test — we have not physically fired these specific decoys; (b) the spoofer must be positioned so its aim covers the victim LiDAR's direction to the decoy (a placement constraint, satisfiable roadside); (c) ego/victim motion across the follow window is from the log, not adversarial.

Tables: `results/tables/stats03_physical_realizability/{by_victim,summary}_20261016_223922.{csv,json}`.

## Step 27 — Bootstrap CIs on the vanish rate (`stats_04_vanish_rate_ci.py`)

Scene-level cluster bootstrap (10k iters, 48 scenes contributing two-wheeler victims) on the exp_06 full-val run. 95% CIs: overall **26.7% [18.1, 35.6]**; by clean-confidence band **0.5–0.7: 64.3% [50.0, 81.5]**, 0.7–0.9: 4.5% [0, 15.0], >0.9: 0% [0, 0], ≤0.5: single sample. The headline and the band structure are both statistically defensible — the 0.5–0.7 interval sits entirely above 50%, the >0.9 interval is a point at zero. Table: `results/tables/stats04_vanish_rate_ci/summary_20261016_224303.json`.

## Step 28 — Second model: the same attack on CenterPoint (`exp_07_centerpoint_optimized_attack.py`)

To answer the "single model" objection, ported the exp_06 optimized ray-constrained attack to a second, architecturally different victim: the **CenterPoint detector + greedy velocity tracker** (`reclat.model.Detector` + `reclat.tracker.Tracker`), a tracking-by-detection pipeline — the natural contrast to JDT3D's end-to-end carried-query design. Same decoy, same black-box placement grid, same victim-across-confidence sampling. Two windows are timed separately: **dirty** (key frames whose 10-sweep point stack still contains injected sweeps — the point-buffer lingering effect) and **follow** (fully clean input — the exp_06-comparable pure-state effect).

Mini smoke test (8 two-wheeler victims, reduced grid): the result is unanimous and mechanistically clean —
- **follow-lost = 0/6 for every victim.** Once the input is clean again, CenterPoint re-detects the two-wheeler immediately and the greedy tracker re-reports it. **No persistent erasure.**
- **dirty-lost > 0** (e.g. 2/2) for most victims: the decoy suppresses the victim *only while its injected points physically remain in the sweep buffer*, not after.

Reading: the persistent-erasure vulnerability is **specific to JDT3D's carry-and-rescore query design, not a property of trackers in general.** CenterPoint keeps no learned per-object state, re-runs the detector every frame and tracks every detection regardless of score, so it recovers the instant the input is clean; it loses the object only during the physical buffer-lingering window, which is not persistence. This is the strong form of a generality result — an explainable architecture-specific vulnerability — and it directly motivates the defence (require fresh sensor support before a carried query survives and is re-scored).

**Full-val result (run `20261016_225217`, same 105 scenes as exp_06):** 92 two-wheeler victims (47 bicycle, 45 motorcycle). **0 of 92 erased after the attack**, including **0 of 14** in the 0.5–0.7 confidence band where JDT3D erased 64%. 85 of 92 were suppressed only during the dirty (buffer-lingering) window and recovered the instant the input went clean. Matched headline: **JDT3D 27% erased-after vs CenterPoint 0%; in the 0.5–0.7 band, 64% vs 0%.** Tables: `results/tables/exp07_centerpoint_optimized_attack/{victims,trials,summary}_20261016_225217.{csv,json}`.

## Step 29 — All-class baseline + paper figures (`exp_06` car+pedestrian run; `plot_08_paper_figures.py`)

Ran the exp_06 JDT3D optimized attack on **car + pedestrian** victims over the same 105 scenes (run `20261016_233610`, 479 victims) to establish class-specificity on full val, not just a mini anecdote.

Result — erasure is **confidence-driven across all classes**, with two-wheelers the acute case:
- Per class overall: car 25/331 (8%), pedestrian 10/148 (7%), vs two-wheeler 20/75 (27%).
- By band (car+ped pooled): ≤0.5 → 62%, 0.5–0.7 → 25%, 0.7–0.9 → 3%, >0.9 → 1%.
- At matched confidence two-wheelers are ~2.5× more vulnerable: in the 0.5–0.7 band, two-wheeler 64% vs car 40% vs pedestrian 13%. Even cars at ≤0.5 are erasable (small n).
- Cars/peds look robust overall only because most are tracked above 0.7 (386 of 479), where the attack fails — it reflects where their confidence sits, not immunity.

Reading: the threat is broader and stronger than "only two-wheelers" — any weakly-tracked VRU or vehicle can be erased — with two-wheelers the most reliably erasable because they are both more vulnerable within a band and more often in the weak band. The architecture result (JDT3D vs CenterPoint) is unaffected.

Figures (`plot_08_paper_figures.py` → `results/figures/paper_figures/*_20261017_165801.{png,pdf}`, house style, colourblind-safe orange/blue/grey, directly labelled):
- `class_specificity`: grouped bars, erasure rate by class × confidence band.
- `model_comparison`: JDT3D vs CenterPoint erased-after, overall and 0.5–0.7 band (27%/64% vs 0%/0%).

Proposal updated: new §2.5 (all-class result + class-specificity figure), model-comparison figure in §5; both figures copied to `claude-output/fig_{class_specificity,model_comparison}.pdf`; recompiled to 10 pages. The confidence scatter (`exp06 plot_06`, `drop_by_confidence_20261016_204519`) already exists; a duration-of-erasure curve is still optional/TODO.

## Step 30 — Defence design + sweep (`src/reclat/jdt3d.py` levers; `exp_06 --max-age/--support-radius`)

Mechanism (from JDT3D.py / runtime_tracker.py): a track query is reported while its fresh score ≥ 0.4, and an inactive (coasting) query is carried for up to `max_age_since_update` frames (stock jdt3d_f3 = **7**). The attack corrupts the carried query so it coasts over the real object and suppresses the fresh detection that would re-acquire it. Added two default-off defence levers to `JDT3DTracker`: `max_age` (cap coast lifetime) and `support_radius` (drop a coasting query with no fresh LiDAR points near its box centre). Verified (`check_06_bbox_coords.py`) that `track_instances.bboxes[:, :2]` are metric LiDAR coords, so the support test is sound; some coasting boxes drift to ±72 m (out of the ±54 pc_range) — unsupported phantoms.

Sweep on 3 scenes with baseline-erased two-wheelers (unmatched victims, so compare distributions): **max_age=1 → every erasure ≤1 frame** (persistence killed); **max_age=3 → still up to 5 frames** (insufficient); **point-support → still up to 3 frames (largely ineffective).** Key finding: the point-support defence fails because the corrupted query sits *on the real cyclist*, whose returns it hijacks to pass the support test. So the effective lever is bounding coast lifetime (max_age→1), which carries a clean-tracking cost to be measured. Next: victim-matched replay (`exp_09`) then clean-data AMOTA for the winner.

## Step 31 — Victim-matched defence replay, larger sample (`exp_09_defence_matched.py`)

Built a victim-matched replay: victims + the best attack placement are fixed once under the stock tracker, then the identical attack is replayed under each defence config measuring the same victims by position (non-adaptive attacker). Ran it on 20 two-wheeler scenes — 43 victims, 16 erased under stock.

**This overturns the Step 30 small-sample optimism.** Mean erased frames (all 43): stock 0.74; **max_age=1 0.95 (WORSE than stock)**; **max_age=2 0.47 (best, −37%)**; max_age=3 0.56; point_support 0.58.

- **max_age=1 backfires.** Several victims get much worse (scene-0780 1→6, scene-0553 2→6, scene-0017 2→5). Coasting is double-edged: the carry mechanism the attack exploits is also what carries a real object through a brief miss, so dropping it immediately turns short losses into long ones. The earlier "max_age=1 works" read was an artifact of 4 victims.
- **max_age=2 is the knee** — gentle enough not to backfire, ~37% reduction — but the defence stays **partial**: 13 of 16 victims still erased to some degree, and one (scene-0100, 0.58 motorcycle at 22 m) is stuck at 6 frames under every config.

Honest conclusion: simple coast-time capping gives only partial mitigation and the intuitive aggressive setting is counterproductive; a strong defence (support-aware / learned gating) is open research. Proposal defence section updated to this honest framing. Table: `results/tables/exp09_defence_matched/{victims,summary}_20261017_203620.{csv,json}`.

**Clean-data AMOTA cost of max_age=2 (authors' `tools/test.py`, full val): AMOTA 0.6084 vs stock 0.6226 — a drop of only 0.014 (−2.3% relative).** Per-class: motorcycle 0.606 (stock 0.637), bicycle 0.407, car 0.738, pedestrian 0.716. So the partial defence (max_age=2) is **cheap**: ~37% reduction in attack erasure for ~1.4 AMOTA points of clean-tracking cost. This is the favourable half of the tradeoff — the defence doesn't meaningfully hurt normal tracking; its limitation is that it's only partial (Step 31), not that it's costly. Log: `~/code/_runs/jdt3d_defence_maxage2.log`.

Also produced: attack architecture figure (`claude-output/fig_attack_architecture.{tex,pdf}`, TikZ) showing the inject+occlude perturbation, the carried-track-query state it corrupts, the carry-to-next-frame loop, and the two outcomes (JDT3D erased after the attack vs CenterPoint immediate recovery). Adaptive-attacker run (`exp_10`, 20 scenes) auto-started after the eval; results pending.

## Step 32 — Adaptive attacker vs the max_age defence (`exp_10_adaptive_attacker.py`)

Non-adaptive evaluation of a defence is not enough; the honest test is an attacker who knows it is there and re-optimizes. For each victim, searched the decoy placement twice — against the stock tracker and against the defended tracker (max_age=2) — measuring each under its own tracker. 20 scenes, 41 victims, 16 erased under stock. Over those 16 (frames erased on clean follow frames):

- **stock attack** (undefended): total 37, mean **2.31**, 16/16 erased.
- **defence vs non-adaptive attacker** (stock-optimal placement, measured on max_age=2): total 16, mean **1.00**, 8/16 erased — the defence roughly halves erasure *when the attacker does not adapt*.
- **defence vs adaptive attacker** (placement re-optimized against max_age=2): total 53, mean **3.31**, 15/16 erased — **worse than the undefended attack.**

**The max_age=2 defence is defeated by adaptation.** Several victims the non-adaptive defence fully protected (0 frames) are driven to 6 frames once the attacker re-optimizes (scene-0344 1→0→6, scene-0553 6→0→6, scene-1064 6→0→6, scene-0780 1→1→6). Capping coast-time just moves the failure mode; the adaptive attacker finds placements that exploit the defended model and erasure exceeds the original. Combined with Step 31 (partial) and the clean-AMOTA cost (cheap, 0.608 vs 0.623), the complete, honest defence story is: **a static coast-time cap is partial and cheap against a fixed attacker but collapses under adaptation — a robust defence is genuinely an open problem.** This is the reviewer-proof framing (adaptive evaluation included). Table: `results/tables/exp10_adaptive_attacker/{victims,summary}_20261017_235631.{csv,json}`.

## Step 33 — Closed-loop safety consequence (`stats_05/06` scenario mining; `exp_11_closed_loop.py`)

Scoping (`claude-output/closed_loop_scoping.md`): CARLA is infeasible here (ARM/GB10, no aarch64 UE build) and would hit the nuScenes↔CARLA LiDAR domain gap, so we decouple — parameterize the measured fault and inject it into a lightweight planner. Scenario mining (`stats_05`): 0/17 erased two-wheelers are in the ego's same-lane corridor (they are tracked 360° around the ego). Trajectory-crossing (`stats_06`): 3/17 come within 10 m, and **1/17 is critical — scene-1064**, a bicycle within 3.8 m of the ego (4.9 m during the blackout).

Built a closed-loop on scene-1064 (`exp_11`): real ego + cyclist kinematics (a junction pull-out — ego stopped, a cyclist crosses dead-ahead at 14 m, then to 3.5 m), a longitudinal yield/AEB planner reacting only to the perceived track stream, with the cyclist removed during the measured ~3 s erasure. **Result: clean perception yields and passes at 3.05 m (no collision); under attack the ego is blind during the blackout, pulls out, and the gap collapses to 0.46 m — a collision; a stateless perceiver (CenterPoint-like, no residual) matches clean (3.05 m, safe).** So the residual erasure alone converts a safe pass into a collision, and the stateless control proves the carried state is the cause. Figure `results/figures/exp11_closed_loop/safety_gap_20261018_113858.{png,pdf}`; result JSON alongside.

Planner refined to a **predictive** yield/AEB (forecasts the cyclist's crossing and holds), so clean perception is safe at *every* pull-out speed — removing an artifact of the first reactive version. Final numbers: clean 3.37 m (safe), attacked **1.34 m (collision)**, stateless 3.37 m (safe).

Sensitivity sweep (`--sweep`, blackout duration × pull-out accel): **clean (blackout 0) never collides at any pull-out speed; a collision appears only under attack once the blackout exceeds ~2–3 s, sooner for more aggressive pull-outs** (8/28 configs collide, all under attack). The blackout axis = the attack's measured erasure persistence, so scene-1064's real ~3 s erasure sits in the collision regime. Figures `safety_gap_*` and `safety_sweep_*`; both embedded in proposal §6.4 (`fig_safety`, `fig_safety_sweep`).

Honest caveats: one real-anchored scenario; a longitudinal (not full 6-DoF) planner; in-path-and-close erasure is rare in the confidence-sampled victim set (1/17) though real. Next: constructed in-path variants beyond this scene.

## Step 34 — Stronger defence: cross-paradigm redundancy (confirmation via `exp_07` on the erased scenes)

Every intrinsic single-tracker fix is defeated by adaptation (Step 32), because the corrupted query hijacks the victim's own returns. Tested a different kind: keep JDT3D but add CenterPoint (stateless) as a VRU safety net — report a road user if either tracker sees it. Ran CenterPoint on the 3 scenes where JDT3D erases two-wheelers: **follow-lost 0/6 for every victim** (reports the two-wheeler on every clean follow frame, even clean-confidence 0.13/0.18). So the hybrid's persistent erasure is **0**. It holds against the adaptive attacker **by construction**: the stateless branch re-detects every frame (Step 28 immunity), so no decoy placement makes it persistently erase on clean input, and the attacker cannot adapt around a paradigm the output no longer depends on. Cost: CenterPoint's lower VRU precision (more FPs) + a second model's compute.

Defence arc now complete and honest: intrinsic single-tracker fixes (max_age, point-support) are partial, cheap, and brittle (defeated by adaptation); the robust mitigation is cross-paradigm redundancy, which works because one paradigm is provably immune, traded against precision/compute; an intrinsic robust gate remains open. Proposal §6.2 updated.

## Step 35 — Population-level erasability (`stats_07_population_rate.py`)

Connected the per-band erasure rate (exp_06) to real-world exposure. Matched every GT two-wheeler on full val to the authors' clean JDT3D output (same 2 m matching as the tracking eval), binned the matched tracking score, and weighted each band by its measured erasure rate. **3,679 GT two-wheelers; 73% tracked (reported ≥0.4); of tracked ones 10%/23%/35%/32% fall in 0.4–0.5 / 0.5–0.7 / 0.7–0.9 / >0.9.** Weighted: **~16–23% of real, currently-tracked two-wheelers are erasable at any moment** (16.5% excluding the under-sampled 0.4–0.5 band) — roughly one in six, consistent with and grounding the within-sample 27%. Answers the selection-bias concern: the headline is not an artifact of victim sampling. Table: `results/tables/stats07_population_rate/summary_20261018_121321.json`; proposal §2.4 updated.

## Step 36 — Intrinsic consistency-gate defence: attempted, fails (informative)

Implemented an intrinsic (no-2nd-model) hijack gate in `JDT3DTracker` (`consistency_gate`): after each frame, restore to the output any established track query (track_query_mask) that is suppressed (its box absent from the output) but still has ≥ `cg_min_pts` fresh LiDAR points within `cg_radius` of its predicted centre — i.e. trust physical evidence over the crashed/hijacked score. Wired into exp_06 (`--consistency-gate`). A/B on the 3 erased-two-wheeler scenes (same attack, reduced grid): **no reduction in erasure** — the gated run erases the same victims by the same amounts as baseline (0969 0.47→3, 0926 0.57/0.61→1/1, 0916 ~0.5→2 in both).

Why it fails (the insight): the hijack corrupts the carried query **comprehensively** — its regressed *position* drifts off the real object, not just its score — so a box restored from the query's own state lands away from the victim (and/or lacks support there), and `find()` (match within 2 m of the real victim) does not recover it. The uncorrupted localization needed to rescue the object does not exist inside the corrupted tracker. This **explains why redundancy is necessary, not merely convenient**: recovery requires an *independent* detection, which the stateless branch supplies and a comprehensively-hijacked query cannot. Defence conclusion is now complete: no intrinsic single-tracker fix (coast-cap, support-prune, consistency-restore) is robust; cross-paradigm redundancy is the robust mitigation (at precision/compute cost); a *learned* intrinsic gate remains open. Proposal §6.2 updated.

## Step 37 — Revision (post-review): Paper 1 rewrite + fixed-placement experiment

Two advisor reviews (both lean positive; Review 2 "recommend acceptance after feasibility nuances + related-work positioning"). Key: FADE (Out of Sight, Out of Track, Bouzidi et al., CVPR 2026, arXiv:2604.00452) shows the same persistent query-state corruption for **2D camera MOT** — so we cannot claim "first." Verified FADE is 2D/camera/white-box-PGD/simulated-sensor/no-hardware, with no VRU/exposure/3D/LiDAR/safety; our moat is the physical LiDAR spoof on a 3D AV tracker + VRU/exposure + safety + defense.

Paper 1 (`claude-output/paper1/`, two versions: `paper1_general` single-col, `paper1_usenix` two-col, shared `paper1_body.tex`+`paper1_refs.tex`) A-tier revision done: FADE positioning + comparison table, dropped all "first/novel", softened over-claims (immune→tested, robust→holds-in-our-setting, family→three-level claim), **timing fix (K=10 sweeps = 0.5 s not ~1 s; 20 Hz sweeps / 2 Hz key frames)**, population auditability (counts, 0.4–0.5 caveat, "erasable" defined), humanizer pass (no em dashes / AI tells), +3 refs (FADE, Tian 2410.20893, ATLAS 2606.02924).

**Fixed-placement experiment (`stats_08_fixed_placement.py`, no new run — from the exp_06 trials table):** a reduced-knowledge attacker committing to ONE placement for all victims (best-on-average = 1.5 m decoy offset) still erases **16% (12/75)** of two-wheelers, **43% (12/28)** in the 0.5–0.7 band, vs the **27%/64% oracle** (best-per-victim). So the attack is deployable without per-victim tuning; the oracle rate is an upper bound. Folded into the paper. Table: `results/tables/stats08_fixed_placement/summary_20261018_150703.json`.

## Step 38 — Tier B revision experiments (correlates, tau-sensitivity, additive-only)

- **Correlates (`stats_09_correlates_tau.py`, no run):** clean confidence falls with range (corr −0.56 two-wheelers, −0.42 car+ped); erasure rises with range (car+ped 2.7% <15 m → 18.5% >35 m, mean conf 0.88→0.73). Distant VRUs are the risk hotspot.
- **tau-sensitivity (same script, from best_victim_min_score_after):** holding the sampled victims fixed, erasure is flat for τ≤0.4 (attack drives score to ~0) and rises to 35% at τ=0.45, 45% at τ=0.50. Raising the reporting threshold worsens the residual; lowering it below 0.4 does not help and adds clean-data FPs. Threshold tuning is not a defence. (`results/tables/stats09_correlates_tau/summary_20261018_150913.json`)
- **Additive-only ablation (`exp_06 --no-occlusion`, GPU run, 3 scenes):** disabling occlusion (injection-only, easier for a spoofer) still erases the lower-confidence victims (0969 0.47→3, 0916 0.52→2 unchanged), but two borderline bicycles (0926 0.57/0.61) survive (min score 0.41/0.42 vs erased with occlusion). Injection alone suffices for the most vulnerable; occlusion extends to borderline victims. Strengthens realizability.

All three folded into Paper 1 and removed from the future-work promises. Tier B done except point-sparsity/occlusion/ego-motion correlates (left as future work in the paper). Paper 1 now 15 pp (general) / 10 pp (usenix) with real numbers. Remaining: Tier C (defence precision/recall/compute + fusion rules + temporal-consistency detector eval) and Tier D (safety breadth), then Paper 2 (FutrTrack).

## Step 39 — Tier C: redundancy defence cost (reviewer Q5)

`exp_12_redundancy_cost.py`: CenterPoint VRU (motorcycle+bicycle) detection vs nuScenes GT on a clean 15-scene subset (584 key frames). The safety net's trade-off, by reporting threshold: recall 0.74 / precision 0.26 / 5.7 FP per frame at 0.2; recall 0.61 / precision 0.69 / 0.75 FP per frame at 0.4; **~200 ms/frame** added compute. The recall recovers the erased victims; FPs + compute are the price. Fusion-rule design folded in: **OR on VRU classes** (recall-first, never miss a road user either tracker reports), **AND on cars** (precision-first, suppress the stateless branch's car FPs). Combined dirty-window attack on both branches left as future work. Table: `results/tables/exp12_redundancy_cost/summary_20261018_152342.json`.

Tier C decision: the temporal-consistency detector eval is left as the paper's stated future work — the "current-frame detector is blind to a clean-frame residual" claim is near-definitional (a missing object on a self-consistent clean frame yields no anomalous detection), so it is argued, not assumed. Paper 1 now 16 pp (general) / 10 pp (usenix). Remaining: Tier D (safety breadth) optional, then Paper 2 (FutrTrack).

## Step 40 — Review 3/4 items #1 (timing) and causal control folded into Paper 1

Review fix #1 (verify durations from real timestamps; separate "spoof ends" from "input fully clean"). `check_07_timing.py` on scene-0969: median sweep interval 49.7 ms (**20.1 Hz**), key cadence 0.500 s; spoof = 10 modified sweeps spanning 0.45–0.50 s; last dirty key still holding injected points, first fully-clean input at +0.5 s, so a ~0.55 s buffer-clearing gap sits between the spoof stopping and the tracker input being clean. Folded the verified timeline into `paper1_body.tex` (background-rates sentence, attack-procedure paragraph) and split `fig_attack_architecture.tex` into a "spoof ends" marker, a buffer-clearing band, and an "input fully clean" marker, with the "harm persists on clean input" brace moved to start only at the fully-clean marker. Fig. 1 caption updated for the two-marker split; concept PDF recompiled and copied to `paper1/`.

Causal control (`exp_13_causal_control.py`, 5 clear two-wheeler victims across scene-0969/0926/0916): at the first clean follow frame, intervene on JDT3D's carried state and run forward on identical clean input. **attacked** mean 2.0 follow frames lost (5/5 erased); **clean-swap** (overwrite carried state with an unattacked run's state) mean 0.0 (0/5 erased); **reset** (drop carried state) mean 1.0 (3/5 erased). Swapping in the clean carried state with input held identical removes the erasure entirely → isolates the corrupted carried query, not the current input, as the cause; reset recovers most but not all (a dropped track must be re-acquired). Folded into §5 as subsection "Isolating the carried state as the cause" (`\label{sec:causal}`), cross-referencing `sec:attack` (mechanism) and `sec:defence`. Table: `results/tables/exp13_causal_control/summary_20261018_154853.json`. Both versions recompile with 0 undefined refs: general 16 pp, usenix **11 pp**.

Review fix #2 (evaluated fused-defence *system* table) **DONE**: `exp_14_fused_defense.py` (10 scenes, 389 key frames, τ_CP=0.3) measured clean VRU precision/recall/FP-per-frame and per-frame runtime for JDT3D alone (P 0.634 / R 0.682 / 1.26 FP / 379 ms), CenterPoint alone (0.511 / 0.670 / 2.05 FP / 201 ms), and the hybrid OR-for-VRU union dedup 2 m (0.453 / **0.738** / 2.85 FP / 580 ms). OR raises VRU recall above either tracker; precision falls 0.63→0.45, FP ~doubles, runtime 0.58 s (two models). Table: `results/tables/exp14_fused_defense/summary_20261018_163609.json`. Folded into §6 as subsection "The defended system, end to end" (`\label{sec:system}`, Table `tab:system`) with a persistent-erasure column (undefended JDT3D = yes up to ~3 s / 12–27%; CenterPoint & hybrid = none) and the coast-cap internal fix noted in the caption (halves erasure vs fixed attacker, defeated by adaptive, 0.608 vs 0.623 AMOTA) rather than given fabricated VRU P/R. USENIX table shrunk (tabcolsep 3 pt, bare ms) to fit the single column. Final: both versions 0 undefined / 0 errors, **general 17 pp, usenix 11 pp**. Reviews 3/4 items #1 and #2 + causal all folded in; Paper 1 draft checkpoint ready, next is Paper 2 (FutrTrack).

## Next steps — TODO

20. (DONE for the placement search, Steps 24–25) Optimized attack on JDT3D. Ray-constrained phantom built and validated (Step 24). Black-box placement search run on mini and on full-val two-wheeler scenes: 27% of sampled motorcycles/cyclists (median confidence 0.57) erased for up to ~3 s after the attack, from a placement beside the victim. Remaining: (a) extend the search to box size / point-count / K and vary the attack time; (b) gradients through the model to the injected points (differentiable voxelization, or feature-level first); (c) physical realizability of the injected returns — **DONE, Step 26: 19/20 vanish cases are within demonstrated spoofer capability (median decoy 75 points vs a 6,500-point modern ceiling; occlusion within the 20°×16° removal window).**
21. (DONE, Step 22: data verified and extracted, 0.6226 AMOTA reproduced) Full nuScenes val: many more victims near the threshold, the paper's 0.621 AMOTA, longer sequences.
22. (DONE, Step 23: 3.2% of boxes per frame, 34% of tracked objects at least once) How common are marginal objects? Share of real objects (matched to ground truth) whose clean score is within 0.05 of the threshold, by class and range. This sets how often a delayed loss can occur without any optimization.
23. Defence sketch: drop low-scoring queries on the first clean frame; measure residual and tracking accuracy.
24. Try to build MV2DFusion (camera + LiDAR) here; if it does not build, decide on an x86 machine.
25. CenterPoint side: validate `tracker.py` against the original; tracker policy variants; re-injection test.
26. Confidence intervals: done for exp03–05 (Step 21); rerun on full-val tables once they exist. Aggregate plots across all experiments still TODO.

## Step 41 — All paper data-figures restyled to the helpers-notebook house style

User asked that every paper figure follow `helpers/figures_notebook.ipynb` (a style reference; its own plots are generic ML examples, what matters is its matplotlib config) and that any new figure use it too. Captured the notebook config as a reusable module `src/reclat/figstyle.py`: `text.usetex=True` (Computer Modern; machine has latex+dvipng+gs, verified), 9 pt type, palette red `#B85450` / light-red `#EA6B66` / grey `#666666` / green `#82B366` / blue `#6C8EBF`, grid alpha 0.35 behind data, black bar edges, legend frame lw 0.5, PDF save bbox tight pad 0.01; plus a `tex()` escaper for LaTeX-safe labels and `apply/grid/finish/save` helpers. Rewrote `plot_08_paper_figures.py` (class_specificity, model_comparison) and `plot_09_persistence.py` (persistence) to read the same CSV tables and render via figstyle; restyled the two plot blocks in `exp_11_closed_loop.py` (safety_gap, safety_sweep) and re-ran the closed-loop trace + sweep (CPU; numbers reproduce exactly: clean 3.37 m / attacked 1.34 m collision, 8/28 sweep configs collide). Copied the five restyled PDFs into `claude-output/paper1/` as `fig_{class_specificity,model_comparison,persistence,safety,safety_sweep}.pdf`. `fig_overview` and `fig_attack_architecture` stay TikZ (concept diagrams, not CSV-driven). Both paper versions recompile 0 undefined / 0 errors, general 17 pp / usenix 11 pp. Convention saved to memory (usinex-figure-style).

## Step 42 — Matched figure text size across both paper versions

The general (single-column, 11 pt) version was displaying `width=\columnwidth` data figures at 6.5 in vs the USENIX column's 3.335 in, so plot text rendered ~1.95x larger there. Measured the USENIX column at 241.02 pt, defined `\newlength{\dfigw}\setlength{\dfigw}{241.02pt}` in both wrappers, and switched the five data-figure includes in `paper1_body.tex` from `\columnwidth` to `\dfigw` (fractions kept: class_specificity \dfigw, model_comparison 0.82, persistence 0.92, safety/safety_sweep 0.9). USENIX is unchanged (\dfigw = its column); the general version now shows those figures at the same absolute width, so plot text matches physical size in both. The two TikZ concept diagrams (fig_attack_architecture, fig_overview) stay at `\columnwidth` (they span the column by design). Verified by rendering the class-specificity page from each PDF: identical figure width and text size. General recompiled to 16 pp (was 17; figures smaller), USENIX 11 pp, both 0 undefined / 0 errors.

## Step 43 — Paper 2 scaffolding and code-structure decision

Starting Paper 2 (FutrTrack camera+LiDAR fusion extension); user may later merge both papers into one USENIX submission. Decision: **one shared `implementation/` codebase, separate paper doc folders.** Reused for Paper 2: `data.py`, `paths.py`, `figstyle.py`, the ray-constrained attack primitives, and `jdt3d.py`/`model.py` (the first Paper-2 experiment replays the Paper-1 LiDAR-only spoof against FutrTrack). New: `src/reclat/futrtrack.py` (fusion wrapper), camera-image loading added to `data.py`, `scripts/exp_15_*` onward (continue numbering), results auto-namespaced under new `results/tables/exp1x_*` dirs. A fork was rejected because it would duplicate the shared modules and block an easy combined paper. Paper document folder created: `claude-output/paper2/` (paper2_body skeleton with section scaffold + TODOs, paper2_general/paper2_usenix wrappers mirroring Paper 1, paper2_refs copied from Paper 1 as the starting bib). Both versions compile clean (general 4 pp, usenix 3 pp skeleton). Immediate next real step: source/build FutrTrack (code+weights) on the ARM+GB10 box, then run RQ1 (the decisive LiDAR-only-spoof-vs-fusion experiment).

## Step 44 — Camera-rescue check (Paper 2 RQ1, Level A geometric cut)

`exp_15_camera_rescue.py`: for the 20 erased two-wheeler victims (exp_06 run 20261016_173651), replay clean JDT3D per scene to recover each victim's global position, match to the nuScenes GT instance by full xy, and over the blackout key frames measure the victim's projected pixel height in the best-viewing camera + nuScenes occlusion/visibility level. No detector, no pixels needed (projection uses calibration JSON only).

Result (8/20 matched by position; 12 unmatched = victim id absent on replay or no GT within 2 m): every matched victim is camera-visible on some frame; **max pixel height 40-80 px for 5 victims, >=80 px for 3** (median of per-victim max 75.5 px); none under 40 px; victims_never_visible = 0. nuScenes visibility across 46 victim-frames: v0-40 = 16, v40-60 = 10, v60-80 = 2, v80-100 = 18, so **57% of observations are partially occluded (<60% visible)** but ~40% are clearly visible (v80-100). Table: results/tables/exp15_camera_rescue/summary_20261018_175845.json.

**Interpretation:** the cheap geometric check does NOT hand us the strong "camera is blind, fusion can't help" outcome. The erased victims are large enough in the image and clearly visible on a meaningful fraction of frames, so a camera branch could plausibly keep the track. Settling whether fusion actually rescues them needs a real camera detector (Level B) or the full fusion tracker. Caveat: "visible pixels" != "detector/tracker fires", and 57% occlusion leaves real room for the attack to still win; geometry alone can't claim it.

**Blocking prerequisite discovered:** only `samples/LIDAR_TOP` is on disk (34,149 sweeps); **no camera images are downloaded** (`samples/CAM_FRONT` etc. empty). Every Paper-2 fusion path (Level B camera detector, or any fusion tracker incl. Li-ViP3D++) needs the nuScenes camera JPGs, which are a large download. This is a hard prerequisite to flag before proceeding.

## Step 45 — Download nuScenes camera keyframes (Paper 2 prerequisite) — RUNNING

Camera-rescue check (Step 44) ruled out the cheap "camera is blind" win, so Paper 2 needs the camera images. Dataset on disk was LiDAR-only; disk has 2.9 TB free. Motional public bucket ships bundled blobs (keyframes+sweeps), so the download is the 10 `v1.0-trainvalNN_blobs_camera.tgz` (~165 GB total: 16.4/15.4/15.5/16.6/13.8/13.5/15.0/15.6/18.0/25.4 GB); only the `samples/CAM_*` keyframes (~40 GB) will be extracted, camera sweeps skipped, blobs deleted after. Launched to `~/data/nuscenes_cam_dl/` (urls.txt = the 10 camera blob URLs):
`setsid nohup sh -c 'xargs -P 4 -n 1 wget -c -q < urls.txt' > ~/code/_runs/nuscenes_cam_dl.log 2>&1 &`
~20 MB/s at start, ETA ~2 h. Live progress: `bash ~/code/_runs/cam_dl_progress.sh`. Completion watcher: `~/code/_runs/cam_dl_watch.sh`. Next after download: extract keyframes, then build DETR3D (weights available) for the Level-B camera-detector check on the erased victims during blackout. Why nuScenes not KITTI: our victim models (JDT3D, CenterPoint, fusion trackers) are nuScenes-trained, nuScenes has 6 surround cameras (KITTI is front-facing only, so "camera rescue" is ill-posed), rich two-wheeler classes, query-based trackers benchmarked on it, and comparability with Paper 1.

Decision (2026-10-18, user): KEEP the downloaded blobs, delete nothing. Extraction will pull only `samples/CAM_*` keyframes (~40 GB) into `~/data/nuscenes_trainval` via `tar --wildcards -xzf <blob> -C ~/data/nuscenes_trainval 'samples/CAM_*'`; the blobs stay in `~/data/nuscenes_cam_dl/` so the 12 Hz camera sweeps (~125 GB, unused by our keyframe-based models) remain recoverable without re-downloading. Disk has 2.9 TB free, so no cleanup needed.

## Step 46 — Paper 1 strengthening: safety breadth (broader erased-VRU pool) — RUNNING

The safety section rested on one closed-loop collision (scene-1064); the mining (stats05/06) showed the original 20-victim sample held only 1 collision + 3 near-misses, because most erased VRUs are off the ego's path. To turn the single anecdote into a distribution, expand the erased pool: ran the fast fixed-placement attack (best placement 1.5 m / angle 0 / yaw 0 = 1 placement, ~39x faster than the search) over ALL 150 official nuScenes val scenes with all two-wheelers per scene (`--victims-per-scene 50 --distances 1.5 --angles 1 --yaws 1 --victim-classes motorcycle bicycle`). Produces a much larger victims CSV; then stats06 (trajectory crossing / blackout exposure) on it gives the exposure distribution (how many erased VRUs come within N m of the ego during the blackout), with scene-1064 kept as the worked closed-loop collision. The full closed-loop planner is NOT generalized to all victims (its "safe because the driver waited / unsafe because the AV proceeds" counterfactual is clean only for the junction pull-out; generalizing risks contrived scenarios). GPU run launched on the Spark (camera download is network-bound, GPU was free); log ~/code/_runs/safety_breadth_attack.log, watcher safety_breadth_watch.sh. Note: DETR3D camera check must wait for this to free the GPU.

## Step 47 — Safety-breadth exposure (stats06) + camera-detector check (exp_17)

Safety-breadth attack (Step 46) finished: 17 erased over all 150 val scenes (victims_20261018_235459.csv). stats06 on it: 10 matched, 2 near-miss (<=10 m over 8 s), **0 critical-blackout** (none within 10 m during the erasure window; closest 13.5 m). scene-1064 not reproduced by the single fixed placement. NULL as a strengthener — corroborates that safety-critical geometries are rare but adds no collision. Paper §Safety left unchanged (honesty guardrail: do not fold a weak result in).

Camera-detector check (exp_17, Paper 2 RQ1 Level B): torchvision Faster R-CNN COCO on the Spark (modern stack, no old-stack issue). On the erased victims during the blackout: 5 matched victims (12 unmatched by the tracker-replay+GT<=2m matcher), 28 victim-frames all in-camera, **frac_frames_detected = 0.57, frac_victims_ever_detected = 1.0**. Per-frame: close/clear victims detected at 0.4-0.98 conf (scene-0926 bicycle 4/5 frames, scene-0927 moto 5/6), fading as they recede (scene-0916 2/6). => The camera is NOT blind to the erased VRUs; it sees them ~57% of frames and every victim at least once. Points to outcome (2): the camera branch could plausibly rescue the track, so we CANNOT claim "fusion can't help" for free; settling it needs the actual fusion tracker. Caveat: only 5 matched (small, weak matcher). Tables: results/tables/{stats06_trajectory_crossing,exp17_camera_detector}/*_20261019_*.

## Step 49 — Attacker-effort dose-response within the physical envelope (`exp_19_effort_sweep.py`) — DONE, FOLDED IN

**Result (run `20261019_140038`, 75 two-wheeler victims, 1,319 configs):** the attack is **effort-saturated at the realistic baseline** — no knob beats it, and everything stays inside the spoofing envelope.
- In-harness baseline (K=10, ×1.0 size, ×1.0 budget) = 24% erasure (reproduces the 27% headline up to replay call-order divergence), median decoy 75 pts.
- **Duration K:** knee at ~0.5 s — K=4/6→5%, K=8→8%, **K=10→24%**, K=14→20%, K=20→28% (flat past the knee, within noise). Decoy stays 75 pts at every K.
- **Injected points:** saturates at the real-car count — 0.5×→15%, **1×→24%**, ≥2×→21% (caps at 137 pts geometrically; more points slightly *hurt*).
- **Decoy size:** car-sized is best — 0.8×→19%, **1.0×→24%**, 1.3×→13%, 1.6×→9% (bigger *lowers* erasure).
- **High-confidence robustness under max effort:** of 410 configs applied to ≥0.9-confidence victims, **1 erasure**. The 0.75/0.9 ceiling is structural, not under-powered.
- **Envelope:** max injected points across *all* configs = **2,292 < 6,500** modern ceiling. Never had to leave the realistic region.

Reading: the effective decoy *is* the realistic decoy — pushing duration/points/size past the real-car setting gives flat or declining erasure. Strengthens realizability and pre-empts "did you try harder?" Folded into Paper 1 §Evaluation: the old small-subset "Sensitivity to attack parameters" subsection (12-scene, reduced grid, 41% numbers) was **replaced** by "Effort saturates at the realistic setting" (`\label{sec:effort}`) using the full-val envelope-tagged numbers + new Figure `fig:effort` (`plot_12_effort_sweep.py` → `results/figures/paper_figures/effort_sweep_20261019_140730.{pdf,png}`, house style via figstyle, copied to `claude-output/paper1/fig_effort.pdf`). Both versions recompile 0 errors / 0 undefined: **general 17 pp, usenix 12 pp**. Tables: `results/tables/exp19_effort_sweep/{summary,curve}_20261019_140038.{json,csv}`.

## Step 51 — Review triage (3 advisor reviews) + Tier 1 revision edits + causal expansion (RUNNING)

User supplied 3 independent reviews of Paper 1 and asked which to action. Triage: the three overlap heavily and converge on a small core. Verdict — Review 2 (rigor/honesty cleanups, cheap, highest ROI), Review 1's top-3 experiments (causal n=5→20, generality, safety distribution), Review 3 = thorough checklist but mostly lower-priority questions/future-work. Agreed plan: do all of Tier 1 (cheap edits) + Tier 2 #1 (causal expansion) now; skip hardware, SCATR pilot (no code), 10 Hz output-rate, extra correlates, physics-aware-detector proxy this cycle. Flagged: the "more safety scenarios" ask is a trap — Step 47 already showed in-path erased VRUs are rare (0 critical/150 scenes), so the honest version is a TTC/min-separation distribution, not manufactured collisions.

**Tier 1 edits applied to `claude-output/paper1/paper1_body.tex` (both versions recompile 0 errors, general 18 pp / usenix 12 pp):**
- Demoted "one in six" population estimate out of the abstract + intro contributions; now leads with the measured-band 16\% (22.8\% stays in the body as the imputed figure). [R2/R3]
- Narrowed the adaptive-defense overclaim: "every state-hygiene fix defeated by an adaptive attacker" → "each is partial or ineffective, and coast-time capping (the one that helps vs a fixed attacker) is defeated by adaptation" — only max_age got a genuine adaptive re-opt (Step 32). Abstract + intro + already-narrow §defence. [R2]
- Defined the fixed-placement interval precisely: 200 random 50/50 scene splits, held-out mean 12\%, 2.5--97.5 percentile [5.3\%,17.5\%] (from `stats10_heldout_placement/summary_20261018_154925.json`). [R2]
- Softened my Step 49 effort-sweep wording: dropped "within sampling noise" (28\% at K=20 vs 24\% at K=10) → "no reliable improvement / no consistent gain past the knee." [R2]
- Reconciled denominators: §Safety now states 17 of the 20 erased two-wheelers match a GT instance within 2 m (the other 3 unmatched); §Eval already had 105 scenes / 48 with two-wheelers. [R2]
- Defined "carried state" in §causal (propagated track-query tensors: per-query features, reference positions, scores, ages, identities). [R2]
- Defense-table protocol note (§system): the "persistent erasure" column is carried from the under-attack §arch experiment, not measured on the clean subset; the 10-scene/389-frame system table and the 15-scene/584-frame redundancy-cost numbers are separate measurements, not line-for-line comparable. [R2]
- Moved Ethics + Open Science out of §Discussion into end `\section*{Ethics considerations}` / `\section*{Open science}` (CFP requires these as proper sections before references); revised open-science wording to "artifact not yet available; intended to reproduce; will submit for artifact evaluation" (no implying already-reproducible). [R1/R2]

**Tier 2 #1 (causal expansion) DONE, FOLDED IN** (`exp13_causal_control/summary_20261019_151419.json`, 48 scenes, ~57 min): lifted the decisive clean-state-swap experiment from n=5 to **n=15 erased victims**. Result strengthens cleanly: **attacked** mean 1.53 frames (15/15 erased); **clean-swap** mean 0.0 (**0/15 erased** — swapping in clean carried state removes the erasure in every case); **reset** mean 2.13 (10/15 still erased — reset is NOT a clean recovery: it fully restores 5/15 but leaves the rest erased *longer* than the attack because a dropped track must be re-acquired). §5.1 (`sec:causal`) updated with the n=15 numbers + the honest reset framing (only replacing corrupted state with uncorrupted state removes the harm, which is why coast-time capping is partial). Both versions recompile 0 errors (general 19 pp, usenix 13 pp). Causal run freed the GPU at 16:10 and the queued `exp_20`/`exp_21` auto-started (Step 53).

## Step 53 — Prior-work comparison: triage + CPU related-work edits (DONE) + GPU baseline queue (QUEUED)

User supplied 2 more reviews ("comparison with previous works"). Triage: both converge; most citation work already done (FADE table + Tian/ATLAS/Hallyburton/Cao/Sato/ADoPT/3D-TC2 all cited). Value = turning citations into controlled baselines + fixing one real conceptual hole. Flagged the hole plainly: the §residual "temporal detectors don't help" argument ignores that a detector flagging the dirty window could *reset* the tracker and prevent the residual — so "no clean-frame alarm" ≠ "defense ineffective."

**CPU edits DONE (both versions recompile 0 errors, general 19 pp / usenix 13 pp; body ~11 pp within limit):**
- §residual rewritten to address detect-and-reset honestly: concede it is a real defense path, give two bounds in our setting (ray-constrained decoy may give a temporal-consistency check no signal during the dirty window; a reset is the coast-time drop whose cost/brittleness we already measure), scope the claim to "inspecting clean frames alone doesn't surface the residual," not "detection-and-reset is impossible."
- New positioning matrix `tab:position` (Hallyburton'22 / Tian'24 / ATLAS'26 / FADE'26 / Ours × LiDAR, Phys-constrained, attacks-tracking, post-attack, clean-follow residual, state-causality) — the matrix both reviews drew. No prior attack combines the last three.
- Softened the FADE table "Persistence" row "qualitative, sequence averages" → "reported as sequence-level averages" (Review-1 caution against mischaracterising FADE).

**GPU baseline queue (QUEUED behind the causal run; both scripts syntax-checked, f1 cfg/ckpt confirmed present):**
- `exp_20_attack_baselines.py` — full / injection-only / removal-only / none on the same 75 victims at their best placements, identical clean-follow metric. Removal-only (REMOVE_R=1.2 m) = Cao'23-style disappearance with no decoy → tests whether the residual is the carried-query hijack or mere removal. Builds the attack-baseline table both reviews asked for.
- `exp_21_generality.py` — same attack transferred to the **jdt3d_f1** config (second checkpoint, both exist at `~/code/checkpoints/jdt3d/jdt3d_f{1,3}.pth`); f3-tuned placements → lower bound for f1. Addresses the single-checkpoint concern (SCATR still has no code).
- Queue runner `~/code/_runs/queue_gpu.sh` (pid 286059) waits for causal pid 217449 to exit, then runs exp_20 then exp_21 sequentially (never two heavy GPU jobs at once). Watcher armed for QUEUE COMPLETE.

Deferred this cycle: Tian/PGD digital-attack adaptation (needs differentiable voxelization, heavy caveats), full ADoPT/3D-TC2 reproduction, ATLAS harness — removal-only + the detector-timeline text cover the key questions cheaply.

**Queue completed (16:52).**
- **`exp_20` attack-baselines DONE, FOLDED IN** (`exp20_attack_baselines/summary_20261019_163952.json`, 75 victims, same placements, identical metric): none 0% / **removal-only 6.7%** (mean 0.07 fr) / injection-only 16% / **full decoy 21.3%** (mean 0.41 fr). Clean, strong result: brief removal of the victim alone rarely persists (recovers once returns come back), while the decoy erases 3x more because it leaves a corrupted carried query — i.e. **the residual is the query-hijack, not mere disappearance** (the Cao'23 comparison). Replaced the old small "Injection versus occlusion" paragraph (4 victims) in §Eval with a "What the residual needs: a hijack, not mere removal" paragraph + `tab:baselines`. Both versions recompile 0 errors (general 19 pp, usenix 13 pp).
- **`exp_21` generality (jdt3d_f1) EXCLUDED — artifact, NOT in paper.** Reported 98.6% erasure, but diagnosis shows it's not trustworthy: under f1 the class+range victim-matching collapses multiple exp_06 victims onto the same high-score f1 track (identical 0.994 scores, several per scene), f1's score calibration is entirely different (mean clean 0.965 vs the real 0.47–0.99 spread; 68/71 matched victims land in the >0.9 band), and nearly all are "lost" for the full 6-frame follow window — i.e. f1 drops tracks pathologically in this transfer harness, not evidence of the attack. A proper generality test would need a fresh placement search on f1's own confidence-sampled victims (another GPU run), and f1 may not be an apples-to-apples second victim anyway. Decision pending user: redo f1 properly, or rely on the existing CenterPoint architecture contrast + shared-mechanism argument (already in §arch, three-level claim) and wait for SCATR code.

**Step 54 — Option A tried, f1 degenerate → Option B.** Added `--cfg/--ckpt` passthrough to `exp_06`; ran the *proper* fresh per-victim placement search under jdt3d_f1 (smoke, 5 two-wheeler scenes). Result is degenerate and not usable: **f1 scores essentially every tracked two-wheeler at ~0.97–0.99** (saturated, no confidence spread), and the attack drives them all to min 0.00 for the full 6-frame window. Because f1 has no low/mid confidence band, the confidence-dependent comparison that is the core of the f3 story (64% at 0.5–0.7, robust >0.9) cannot be formed — f1 is not an apples-to-apples second tracker in our harness (likely different score calibration). Per the user's rule ("if not good, Option B"), **killed the run and went Option B: rely on the CenterPoint architecture contrast (already in §arch, the strong direction — a different paradigm is immune) + the three-level shared-mechanism claim + wait for SCATR code.** No paper change (the honest generality position is already in §Architecture-Specificity). f1 is NOT mentioned in the paper.

**Step 55 — Table widths (user request).** Table 4 (`tab:fade`, FADE comparison) → `table*` full two-column width with roomier p-columns; Table 5 (`tab:position`, positioning matrix) → wrapped in `\resizebox{\columnwidth}{!}{}` to fill exactly one column; also fixed Table 2 (`tab:baselines`) which overflowed the column by 43 pt (same resizebox). Verified on rendered usenix p.11: Table 4 spans both columns at top, Table 5 fills the left column. Both versions 0 errors (general 19 pp, usenix 13 pp).

## Step 52 — Tier 2 #3: safety-geometry distribution over the erased VRUs (`stats_11_safety_distribution.py`) — DONE, FOLDED IN

The honest version of reviewers' "more than one safety scenario" (manufacturing extra collisions would be contrived; Step 47 showed in-path erased VRUs are rare). CPU-only geometry over the headline 20-erased two-wheelers (extends `stats_06`): per victim, min ego--VRU separation over an 8 s horizon, min separation during the blackout window, and a longitudinal TTC proxy from the closing rate. Ran alongside the GPU causal job (no conflict).

**Result (`stats11_safety_distribution/summary_20261019_152532.json`):** 20 erased, 17 matched to GT. Median min separation **20.9 m** (min 3.8 m = scene-1064, max 43.7 m) — most erased VRUs stay well clear because the tracker tracks 360° around the ego. Tail: 1 victim within 5 m overall and during its blackout; min **TTC 0.6 s** (median 7.4 s over 11 closing cases). 0 raw-GT collisions (logged human-driven trajectories didn't collide — the distribution measures *exposure*, not collisions; scene-1064 is the tail case the closed-loop planner converts to a collision). Folded into §Safety as a new paragraph ("How often is an erased VRU in a dangerous geometry?") + Figure `fig:safetydist` (`plot` inlined in the stats script, figstyle; `results/figures/paper_figures/safety_distribution_20261019_152532.{pdf,png}` → `claude-output/paper1/fig_safety_dist.pdf`). Both versions recompile 0 errors: general 18 pp, usenix 13 pp (body ~11 pp; refs + Ethics/Open-Science `\section*` excluded from the 13-pp limit).

Tier 2 #2 (generality via multiple JDT3D F1/F3 configs) is a **GPU** job — queued until the causal run (Step 51) frees the GPU; not started (two heavy GPU jobs OOM the box).

## Step 59 — Seed audit (A1) result + option B (deterministic oracle) running

**A1 seed audit DONE** (`exp22_seed_audit/summary_20261019_221908.json`, deterministic sha256 seeding, 8 seeds): full-decoy headline = **19.8% ± 2.2%** (range 16.0–22.7%), injection 16.5% ± 1.5%, removal 6.7% (det.), none 0%. By band (full): 0.5–0.7 = **49.6% ± 5.2%** (n=28), 0.7–0.9 = 2.8%, >0.9 = **0.0%**. Diagnosis of the 27/24/21.3 spread confirmed: stochastic decoy sampling + process-salted `hash()` seeds + **selection-on-same-draw bias** (the 39-placement search picked each victim's best placement on the same random draw it reported). So 27% was the optimistic tail; seed-robust = ~20%. Story intact (removal ≪ full; confidence-dependence; >0.9 robust). **Shown to the user, not yet in the paper (per their instruction).**

User chose **option B** then authorized adding the stronger of A/B to the paper. `exp_23_oracle_audit.py` DONE (`exp23_oracle_audit/summary_20261020_015306.json`): deterministic 39-placement search, `sha256(seed|scene|victim|pidx)`. **Result: oracle (selection seed) = 28% / 64% band (reproduces the old 27%/64% headline, now deterministic); held-out (8 seeds) = 17.2% ± 1.2% / 41% ± 3; >0.9 = 0%.**

**Key resolution:** 27%/64% and 24%/21% were never inconsistent — they measure *different things*. The oracle (best per-victim placement on its selection draw) = 28%/64%, reproducible; the seed-robust replays = the held-out rate ~17–20%. So we LABEL them rather than pick one.

**Winner: B** (more rigorous — fresh deterministic search + held-out seeds + oracle, one clean pipeline — and recovers the strong 28%/64% reproducibly while honestly exposing ~17% held-out). **FOLDED IN** (both versions 0 errors, usenix 12 pp / general 20 pp):
- Table 1 (`tab:band`) → two-rate format: Oracle erased (rate) + Held-out rate (mean±s.d.). Oracle 28%/64%; held-out 17%±1 / 41%±3. Band n reshuffled slightly (0.7–0.9: 22, >0.9: 24).
- §Eval opening → defines oracle vs held-out + deterministic-seeding note; "28% oracle, 17%±1 held-out".
- Abstract + contributions → "28% at a per-victim placement search (17% on held-out decoy realizations), 64% at moderate confidence".
- Table 2 (`tab:baselines`) → seed-audit numbers (none 0 / removal 6.7 / injection 16.5±1.5 / full 19.8±2.2), relabeled "fixed recorded placements", caption fixed (removed "up to call-order", added deterministic-seeding + mean-over-75-victims notes), heading softened to "Injection produces more frequent residual erasure than brief removal".
- All stray 27% → 28% (fixed-placement subsec, §system text + caption). Persistence caption "20 erased" → "the erased two-wheelers".

**Still pending (NOT done autonomously — for user review):** GT-matched-victim reconciliation (17/20 as real-VRU headline); pull exposure estimate from abstract (reviewer); fixed-placement per-split counts; redundancy clean-detectability wording. Scripts: `exp_22_seed_audit.py` (A), `exp_23_oracle_audit.py` (B).

## Step 58 — USENIX version switched to the official template (`usenix2019_v3.sty`)

User provided the official USENIX template + style links. Downloaded `usenix2019_v3.sty` (not in TeXLive) and copied it into `claude-output/paper1/`. Rewrote `paper1_usenix.tex` from the hand-rolled geometry/twocolumn approximation to the official class: `\documentclass[letterpaper,twocolumn,10pt]{article}` + `\usepackage{usenix2019_v3}` → Times font, 7"×9" two-column block, full-width `\maketitle` title (14pt bold), official abstract heading, colored cite/ref links. The style already loads fontenc/inputenc/microtype/xcolor/hyperref/url, so the wrapper adds only graphicx/booktabs/array/amsmath/amssymb/caption + `\amota` + `\newcolumntype{C}`. `\dfigw` kept at 241.02pt = the official column width (7in−0.33in gutter)/2 = 3.335in, so figures are unchanged. Refs are a manual `thebibliography` (no bibtex); body uses no `\textcolor`/`\url`/`\checkmark`, so no package clashes. Compiles 0 errors, 0 undefined refs, **12 pp** (down from 13 — Times is more compact); verified the title block + two-column Times layout render correctly; general version unaffected (20 pp). Note: `usenix2019_v3.sty` must stay in the folder; grab the exact '27-cycle template from the CFP before final submission in case it is updated.

## Step 57 — Reproducibility-review audit (Track A): seed audit + wording corrections — IN PROGRESS

A rigorous reviewer (reproducibility focus) flagged the 27% / 24% / 21.3% spread across exp_06/19/20 and several claim overreaches. Plan: `claude-output/paper1/PAPER1_PRESUBMISSION.md` (Track A audit first, then Track B = ADoPT). Diagnosed the spread: decoy points are randomly subsampled AND the replay scripts seeded per victim with Python `hash((scene,vid))`, which is salted per process (`PYTHONHASHSEED`) → the "fixed" seed wasn't fixed across runs; borderline victims near τ=0.4 flip. NOT a state-reset bug (get/set/reset are correct).

- **A1 (seed audit) RUNNING:** `exp_22_seed_audit.py` — replays the perturbation modes on the 75 victims at best placement with **deterministic process-stable seeding** (`sha256(seed|scene|victim)`), deterministic modes (none, removal) once, stochastic modes (injection, full) over 8 seeds → reports the headline as mean±std over seeds + per-band. pid 892641, log `~/code/_runs/exp22_seed_audit.log`. Will replace the "up to call-order" caveat with a measured spread and regenerate Table 2.
- **A4 wording fixes DONE (run-independent):** (1) §causal "fifteen victims spanning 48 scenes" → "from fourteen scenes" (verified: the 15 erased victims are in 14 scenes), reframed as replacing the carried-state *bundle* = an oracle causal control, dropped the overclaim that it proves coast-cap partial; (2) effort figure caption "No knob rises above the baseline" → "limited, non-monotonic gains beyond the baseline", and removed "near-optimal attacker" from the body (one-factor sweeps ≠ joint optimization); (3) §residual detect-and-reset: removed the two unsupported bounding claims (decoy gives "no obvious signal"; reset ≡ coast-cap), kept the acknowledgment, noted a realistic footprint doesn't remove temporal cues and that reset ≠ age-based cap. usenix recompiles 0 errors, 13 pp.
- **Pending (needs exp_22 numbers / coordinated pass):** regenerate the headline with ±spread; GT-matched-victim reconciliation (17 as real-VRU headline, state how many of 75 are GT-supported); perturbation heading → "injection produces more frequent residual erasure than brief removal" + clarifications; fixed-placement per-split counts; exposure estimand (narrow or pull from abstract); redundancy clean-detectability condition + keep coast-cap row in the table.

## Step 56 — Paper 1 advisor presentation + V5 review wording fixes

Rebuilt `claude-output/paper1/presentation/paper1_slides.tex` into a comprehensive, story-driven Beamer deck (36 pp incl. 6 section dividers; `aspectratio=169`, red/blue palette matching the paper figures, `\graphicspath{{../}}` to reuse all 10 paper PDFs). Six-beat arc: Problem → Attack → Does it work? → Why? → So what (safety) → Defense → Positioning/close. Full attack+defense detail with current numbers (causal n=15: attacked 15/15 / clean-swap 0/15 / reset 10/15; perturbation ablation none0/removal6.7/injection16/full21.3; effort-saturation; aiming; exposure 16%; fixed-placement 12%; redundancy table). Dropped the stale "we are first" framing and the old n=5 causal. 0 errors; verified title + safety slides render (shrank fig_safety 0.74→0.62 to clear an overfull vbox).

New advisor review (V5, `txt.txt`) rated the paper ~8/10, A*-submission-level, praising exactly the V4 additions (clean-follow def, perturbation ablation, n=15 causal, safety distribution, Table 5). Applied its two cheap honesty wording fixes to `paper1_body.tex`: tab:position caption "No prior attack combines the last three" → "Among the closest works we evaluate, none combines the last three"; tab:fade Attack cell "black-box physical LiDAR decoy within spoofer limits" → "black-box, capability-constrained ray-consistent LiDAR decoy". Both versions recompile 0 errors (general 19 pp, usenix 13 pp). Review's main flagged weakness = generality (one model) — note we already exhausted the cheap route (f1 degenerate, Step 54; SCATR no code). Its top new experiment = actually run a temporal detector (ADoPT) for the detect-and-reset question — the one real pre-USENIX lever (target USENIX Sec 2027 Cycle 2, Jan 26).

## Step 50 — Fig. 2 (system overview) label-overlap fix

User flagged that in `fig_overview.tex` (Fig. 2, the system-overview TikZ diagram) several node labels were wider than their boxes and spilled across the box borders: "Attacker (LiDAR spoofer)", "LiDAR (only sensor)", "Voxel→BEV backbone", "Carried track queries". Fix: in the `\comp` macro, gave the label node `align=center, text width=1.9cm` so any label wraps inside the box, raised the icon to `+0.3` and dropped the label to `-0.33`, and bumped box `minimum height` 1.15→1.3cm for the two-line labels; added manual `\\` breaks to the four long labels. All now sit inside their boxes. Recompiled standalone → `fig_overview.pdf`, copied to `claude-output/paper1/`, both paper versions recompile 0 errors (general 17 pp, usenix 12 pp, unchanged).

### Step 49 method and second-machine note (recorded at launch)

User asked whether "pushing the attack further" strengthens the paper. Answer given: the physical-realizability half is already done (Step 26), and raising the 0.75 confidence ceiling by cranking effort is a *bad* trade if it leaves the demonstrated spoofing envelope. So the useful version is a **within-envelope dose-response**: how erasure scales with attacker effort while every config is tagged against the 200-pt (old 2019–2020) and 6,500-pt (modern NDSS 2024) injection ceilings.

`exp_19_effort_sweep.py` (reuses exp_06 `inject_raycast`-style cast + `find`): replays the attack on the 75 full-val two-wheeler victims (exp_06 run `20261016_173651`) at each victim's recorded best placement, sweeping three effort knobs one-at-a-time around the baseline (K=10 sweeps, decoy ×1.0 size, budget ×1.0 = p90 real-car return count):
- **K** (attack duration): {4,6,8,10,14,20} sweeps (≈0.2–1.0 s)
- **injected-point budget**: {0.5,1,2,4,8}× the p90 real-car budget → the direct "injection effort" dose, tagged vs the 200/6,500-pt ceilings
- **decoy size**: {0.8,1,1.3,1.6}× the car box (footprint/occlusion)
- **attack time**: ±2 key frames (robustness check, not an effort axis)

Per (victim, config) it records erasure flag, min score after, the **actual injected decoy point count** (what a spoofer must fire), and within-old/within-modern envelope flags. Per-victim RNG fixed so a config's effect is isolated from decoy-sampling noise; the in-harness baseline (K=10/×1.0/×1.0) is the reference (call-order divergence from the original 27%, cf. exp_18). Summary gives the dose-response per axis: erasure rate, median decoy points, and frac-within-envelope at each level — so an erasure gain is only counted as real where it stays inside the ceiling.

Launched detached on the GB10 box (data+env are here), pid 4099874, log `~/code/_runs/exp19_effort_sweep.log`; ~1–2 h ETA (48 scenes, 75 victims × ~13 configs). Output: `results/tables/exp19_effort_sweep/{summary,curve}_<ts>.{json,csv}`. Decision rule (user): keep for the paper only if the within-envelope curve is informative; otherwise drop. **Not a paper gap — a nice-to-have strengthener.**

Separately (user): a second GPU box became available — `nvidia-smi` photo shows an **NVIDIA RTX 6000 Ada Generation (~48 GB), driver 610.43.02, CUDA 13.2**, Linux, idle. Almost certainly x86_64 (PCIe Ada card), confirm with `uname -m`. This is the mainstream-wheel machine that unblocks Paper 2's fusion-tracker build (FutrTrack/MV2DFusion) which was painful on ARM; caveat = nuScenes data (LiDAR + 165 GB camera) lives on the current box.

## Step 48 — Aiming-error robustness (Paper 1 strengthener, FOLDED IN)
`exp_18_aiming_error.py` (reuses exp_06 inject_raycast/find): for the 20 erased victims, displace the decoy from its best placement by radius {0,0.25,0.5,0.75,1.0,1.5} m x 6 directions, re-run attack, measure erasure retention. Note: decoy point sampling is random, so 6/20 marginal victims don't reproduce erasure at offset 0 (seed divergence from the original call order) -> report conditional on victims erased at perfect aim. Conditional (n=14): 1.00/0.80/0.80/0.71/0.61/0.51 over the offsets; all-20: 0.70->0.40. Attack tolerates coarse aim (>half effect out to 1.5 m; ~80% within 0.5 m). Folded into §Realizability + Fig fig_aiming (plot_11_aiming_error.py, figstyle). Tables: results/tables/exp18_aiming_error/*_20261019_115923. Unlike safety breadth (Step 47, null), this strengthener landed. Paper now general 17 pp / usenix 11 pp.

## Step 56 — Reconcile paper to audited oracle numbers (28%/17%) after external edits (2026-10-20)
Discovered paper1_body.tex was edited outside this session: two new experiments (exp22_seed_audit 20261019_221908, exp23_oracle_audit 20261020_015306) introduced a deterministic-seeding audit — oracle 28% (21/75 selection seed), held-out-decoy 17.2%±1 over 8 seeds — and Table 1 + eval text were updated to these, but figures and the safety section were NOT regenerated, leaving the 20/27% figures inconsistent (a reviewer caught exactly this). Reconciled everything to the audited numbers:
- Repointed plot_09_persistence (now reads exp23 sel_erased/sel_frames; 21 erased, median 2 frames) and plot_08 (two-wheeler erasure from exp23 sel_erased; model_comparison now 28%, class_specificity bands match Table 1). Regenerated fig_persistence/fig_model_comparison/fig_class_specificity, copied to paper1/.
- Re-ran stats_11 safety distribution on the audited 21-victim set (joined exp23 sel_erased onto exp06 geometry via victims_exp06fmt_20261020_015306.csv): 18/21 matched, median sep 19.1 m, min TTC 0.6 s; regenerated fig_safety_dist; updated §Safety text (18 of 21) and §Disc ("eighteen").
- Text: persistence median 1→2 (para+caption); 16% exposure labeled "exploratory" (abstract/intro/§pop) with unit-mismatch caveat; disambiguated the two held-out rates (17% decoy-realization vs 12% scene-held-out, relabeled + clarifying sentence); verified defense claim narrowed in abstract+contributions (coast-cap adaptive; others ineffective).
- Both versions recompile 0 errors (usenix 12 pp, general 20 pp). All five reviewer points addressed. Note: the 28%/17% audit is now the single source of truth; figure scripts default to it.

## Step 57 — Qualitative attack filmstrip (viz_01_attack_filmstrip.py) — candidate kept, NOT in paper
Built the "box present -> erased" qualitative figure the user asked for: two rows (camera + BEV) of one victim across key frames, box green=tracked / red=erased / orange=decoy. Key fix: the viz must reproduce the audit's erasure exactly, so it now uses exp_23's seeding (sha256(0|scene|vid|best_pidx)) and best placement index on a robustly-erased victim (heldout_rate=1.0), not an independent search (which, with different seeds, failed to erase borderline victims). Also fixed: before-frame now picks the latest pre-attack key where the victim is genuinely tracked (was catching clean-tracking dropouts -> false red). Rendered scene-0100 moto (5/5 follow frames erased, reproduces audit sel_frames=5), scene-0553 (4/4), scene-0927 (2/2), scene-0916, scene-0969. BEV row is strong and reliable; camera row is scene-dependent and weak for the robustly-erased victims (motorcycles behind trucks/cars; JDT3D is LiDAR-only so BEV is the faithful view). User: KEEP scene-0100 as the current candidate, try more victims later and pick the best; do NOT add to the paper yet. Kept as results/figures/paper_figures/filmstrip_candidate.{pdf,png}.

## Step 57b — Filmstrip finalized as BEV-only (user choice)
Tried 7 victims + 3 camera fixes (erasure-centered frame window, zoom-to-victim crop, native nuScenes GT-box projection). Finding: the camera row does not work for erased two-wheelers — they are small (1-2 m), often at the FOV edge or occluded by larger vehicles (which is partly why they are erasable), so the projected box is tiny/unreliable and crops land on nearby cars/trucks. The BEV row is consistently strong and is the faithful view for a LiDAR-only tracker. User chose BEV-only. Added `--bev-only` to viz_01 (single row, decoy points orange to match legend; title/timestamps on the BEV panel). Final candidate = scene-0100 motorcycle, BEV-only: green solid box "tracked 0.57" at t=-0.5 s -> red dashed "ERASED" across 5 clean follow frames (t=+0.0..+2.0 s), reproduces audit sel_frames=5 exactly. Saved results/figures/paper_figures/filmstrip_candidate.{pdf,png}. NOT in the paper yet.

## Step 57c — Filmstrip LiDAR representation: rich version chosen
Compared two BEV renderings on scene-0100 (identical boxes/decoy, differing only in the point cloud): V1 simple = single sweep, all grey (`--simple-points`); V2 rich = 10-sweep buffer (the tracker's actual input) + victim's own returns highlighted blue + orange decoy box. Confirmed the blue points are real, not fabricated: single sweep has 13 points within 1.4 m of the victim (22 m motorcycle), the 10-sweep buffer has 169 — so V1 understates the evidence while V2 shows what JDT3D ingests (169 returns on the object, still no box on the erased frames). User chose V2 (rich). Candidate = results/figures/paper_figures/filmstrip_candidate.{pdf,png} (= filmstrip_v2_rich). viz_01 flags: --bev-only, --simple-points. Still NOT in the paper.

## Step 57d — Filmstrip added to Paper 1 (Fig. 3)
Added the rich BEV filmstrip (fig_filmstrip.pdf, vector) to paper1_body.tex as a full-width figure* at the end of §Attack / before §Evaluation (renders as Figure 3, p.4 usenix), with a caption (scene-0100 motorcycle, 22 m; decoy injected 0.5 s then stopped; 169 victim returns remain in the 10-sweep input on every clean follow frame while the tracker reports no box for ~2.5 s) and a cross-reference in the §Evaluation erasure paragraph ("Figure~\ref{fig:filmstrip} shows a representative erased victim"). All paper figures are the .pdf versions per house convention. Both versions recompile 0 errors (usenix 13 pp, general 20 pp).

## Step 58 — Defense diagrams + "why keep JDT3D" framing
Created two TikZ defense figures in the house style (claude-output/fig_defense.{tex,pdf} = conceptual overview: internal-fixes-fail vs redundancy-holds; claude-output/fig_defense_arch.{tex,pdf} = defended-system architecture: LiDAR -> JDT3D(red, erased)+CenterPoint(green, immune) -> fusion gate(OR-VRU/AND-car) -> planner). User reviewed the architecture one and raised a sharp (reviewer-level) question: if CenterPoint is used for defense and is immune, why keep the vulnerable JDT3D? Grounded answer from exp_14 (clean VRU): JDT3D P0.63/R0.68/1.3FP/379ms/0.62 AMOTA (SOTA, accurate) vs CenterPoint-alone P0.51/R0.67/2.1FP/201ms (immune but noisier) vs hybrid P0.45/R0.74/2.9FP/580ms. Honest tension: for VRU-under-attack alone, stateless-alone beats the hybrid (immune, cheaper, more precise); the hybrid's justification rests on JDT3D's overall accuracy. The system comparison is already Table 3 (tab:system) — kept, not duplicated. Added to §system: (a) fig_defense_arch as full-width Figure 12 (referenced), and (b) a pre-empting sentence ("why keep the vulnerable tracker rather than stateless alone? ... intrinsic single-model fix remains the real objective"). fig_defense (overview) kept as a candidate, NOT added. Both versions recompile 0 errors (usenix 13 pp, general 21 pp). Minor: in-figure bottom takeaway slightly duplicates the caption (left as-is pending user).

## Step 59 — Intrinsic-fix experiment started: fresh-detection heatmap probe (exp_24_heatmap_probe.py)
Started the proposed intrinsic-robustness experiment. JDT3D seeds fresh detection queries from a CenterPoint-style dense_heatmap on the current BEV features. Monkeypatched the model to stash dense_heatmap per frame; reproduced the audited erasure on scene-0100 (motorcycle, 5 frames); measured the heatmap response at the victim on erased follow frames, clean vs attacked. First run had a grid-coordinate bug (clean heatmap read 0 at the victim — impossible); fixed by calibrating the axis orientation on k0 where the victim is known-tracked (orientation = axis-swap; clean k0 heatmap at victim = 0.726 logit, correct).
**Finding:** clean and attacked heatmaps are IDENTICAL on every follow frame — correct, because dense_heatmap is a function of the current (clean) input only, not the carried state. So (1) the fresh-detection SEED is unaffected by the attack by construction; the attack acts DOWNSTREAM in the decoder/suppression where the corrupted carried query suppresses the fresh query. (2) The heatmap at this low-confidence victim is weak (logits -0.8..-1.5 = prob ~0.18-0.44 vs global max ~1.9/prob 0.87) — the independent signal is present but marginal for exactly the victims the attack targets.
**Interpretation:** intrinsic fix is conceptually viable (independent seed survives, no 2nd sensor needed) but must both (a) stop the corrupted carried query suppressing the fresh detection and (b) clear tau on a weak detection. **Decisive next step (not done):** hook the POST-decoder score of the fresh query near the victim in the attacked run — does it clear 0.4 once un-suppressed? Also: this heatmap probe is a research investigation, NOT paper material yet. Result: results/tables/exp24_heatmap_probe/summary_20261020_152732.json.

## Step 60 — Mathematical foundation note (material/MATH_FOUNDATION.pdf)
Wrote a 3-page standalone formal note formalizing the attack as bounded-perturbation reachability on the tracker's carried-state recurrence, with each equation followed by a plain-language explanation (for the advisor). Sections: (1) tracker as controlled dynamical system q_{t+1}=F(q_t,X_t), report iff s_t>=tau=0.4; (2) attack = finite-horizon reachability of the erased set B under physically-bounded input; (3) BOXED rigorous result: erased iff Delta s_t < -m_t (confidence margin) -> predicts the band structure (64% at 0.5-0.7, ~0 above 0.9) and tau-sensitivity (35%/45% at 0.45/0.50); (4) persistence = contraction rate of J_t, capped by max_age; (5) hijack vs removal (q encodes score+position, both corrupted; 6.7% vs 21.3%); (6) honest provable-vs-empirical. claude-output/paper1/material/MATH_FOUNDATION.{tex,pdf}, compiles 0 errors. NOT added to the paper; candidate for a condensed "Threat model, formalized" paragraph (just the §3 threshold-crossing part) pending user decision. Also: the exp_24 heatmap probe (Step 59) assessed as NOT strong/paper-ready (n=1, preliminary) -> not added.

## Step 61 — GT-eligibility + corrected safety matching (V7 Priority 3) [2026-10-24]
**exp_31 (GT eligibility, clean-pass GPU):** matched all 75 sampled victims' clean box at k0 to GT two-wheelers by ACTUAL 2D position within 2 m (tracking-eval criterion), superseding the old stats_06/stats_11 RANGE-ONLY matcher that over-counted (18/21). Result: 54/75 (72%) GT-supported; of 21 erased, 9 GT-matched / 12 unmatched. Three rates now reported: **28%** all tracks (21/75, attack/mechanism), **17%** real GT two-wheelers (9/54, safety), **57%** phantom tracks (12/21). Sensitivity: re-thresholding 2->8 m moves counts by <=1 (matched all <1 m, unmatched all >=8.8 m) -> 2 m not a knife-edge. Added §Eval subsec "Ground-truth eligibility and real-object erasure" (sec:gteligible), all three rates bolded.
**exp_32 (safety distribution, supersedes stats_11):** rebuilt safety geometry over the deterministic 21 with correct XY matching + matched-instance trajectory following. n_matched=9, median min_sep 17.4 m, min 3.8 m (scene-1064), within_blackout<=10 m = 0.
**MATERIAL FINDING — closed-loop collision mis-attribution:** scene-1064 has TWO sampled victims — a bicycle (1-5005, range 28, erased 6 fr~3 s) that is a PHANTOM (nearest GT two-wheeler 53 m away, diagnostic: only one GT two-wheeler in scene = a motorcycle at 33.7 m), and the real motorcycle (1-7503, 0.5 m from GT) erased only 1 fr (0.5 s). exp_11 (and stats_11) range-matched, pairing the real motorcycle's crossing geometry (approaches 3.8 m) with the phantom's 3 s blackout. Across all 9 GT-matched erased victims, NONE is both long-erased (>=2 s) AND close (<5 m); close approaches fall outside the blackout. => reframed §Safety (Option A, user-approved): closed-loop is a consequence demonstration parameterized by blackout duration on a real crossing geometry, NOT a realized 3 s real-object erasure. Softened abstract, contributions bullet, conclusion, limitations (18->9), fig_safety/fig_safetysweep/fig_safetydist captions. Replaced fig_safety_dist.pdf with exp_32 figure (safety_distribution_20261024_202150.pdf).
Scripts: scripts/exp_31_gt_eligibility.py, scripts/exp_32_safety_distribution.py. Tables: exp31_gt_eligibility/, exp32_safety_distribution/.

## Step 62 — Coherent-decoy point/voxel budget (V7 Priority 4) [2026-10-24]
**exp_33 (decoy budget):** for all 21 erased victims, measured per-sweep points, 10-sweep stacked points, and UNIQUE occupied voxels (at JDT3D voxel [0.075,0.075,0.2]) in the k0 accumulation, for original (resampled) vs coherent (reused world template) decoy. Result: per-sweep comparable (orig 47.0 vs coh 42.2), stacked comparable (469.5 vs 421.7), but **unique voxels orig 181.6 vs coh 45.7 (ratio 0.24)** — the coherent decoy occupies ~4x fewer distinct voxels because reused world points collapse into the same cells. => the coherence→potency trade-off (exp_28/29) is PARTLY a reduced distinct-return budget, not coherence alone; an attacker restoring voxel occupancy might keep potency. This cuts against "temporal detection helps" and reinforces redundancy as the headline defense (paper already does). Folded honest caveat into §Defense (line ~667, softened "costs most of its potency / effective bounded defense") and §temporal coherence paragraph (added the 47/42, 182/46 numbers + budget-confound + future-work to disentangle). Ray-constraint bullet already caveated in text ("reusing world-fixed points rather than re-casting ray visibility each sweep"). Script: scripts/exp_33_decoy_budget.py. Table: exp33_decoy_budget/.

## Step 63 — V7-reviewer must-fix triage (3 applied) [2026-10-24]
(1) CRITICAL black-box consistency: §3.3 search objective reworded — selects on REPORTED-confidence drop (victim absent = 0), reads only reported output; below-τ frames_below_active is a post-selection diagnostic, never a search input (verified in exp_06: objective=after_delta_min over out.scores). (2) §4.5 fixed-placement 12%: stated all rates are TRACK-level (28% denominator, not the 54 GT-supported subset); real-object analog lower by ~16.7/28; "lower bound" scoped to track-level. (5) Abstract + contributions: softened temporal "detector flags" → "temporal-support score higher than benign; adapting to lower it reduced observed potency on the attack-responsive subset (partly point-budget)." Items #3/#4/#6 already handled in Steps 61/62. Deferred per user: generality (no SCATR code), foreground-16.7% headline (kept 28% track headline + 17% safety both prominent). Added spoofer-capability table tab:spoofers (Step: §3.5). Open-science artifact URL = PLACEHOLDER (anonymous.4open.science/r/reclat-usenix27) pending real anon repo.

## Step 64 — Second attack target added: SimTrack (generality) [2026-10-28]
Decision (user-approved): add SimTrack (Luo/Yang/Yuille, ICCV 2021; qcraftai/simtrack) as the second attack target for Paper 1 generality, plus CenterPoint+its tracker as a cheap third (SimTrack builds on CenterPoint, same nuScenes data format). Goal: show the erasure attack transfers across where a tracker stores state, with architecture setting WHEN erasure happens, not whether.
Repo check (2026-10-28): repo live, 192 stars, last push 2023-09-08 (no updates since). Checkpoint model_zoo/simtrack_pillar.pth (72MB, pillar, nuScenes) is provided; single-GPU inference only. License CC BY-NC-SA, academic use OK.
Reproducibility caveats (issues #16, #36): USE the provided checkpoint, do NOT retrain — retraining the given config lands ~5-8 AMOTA below the released model; authors say the checkpoint was fine-tuned from a (now dead-linked) detection model. #32 "missing point_pillars_tracking.py" is a non-issue (init file fixed, file unused).
Build: pillar model needs NO spconv (only the voxel backbone needs spconv 1.x); only CUDA code to compile is iou3d_nms. Old pins (nuscenes-devkit==1.0.5, motmetrics<=1.1.3, Pillow<=6.2.1). Build on the x86 box.
Track-lifetime finding (read tools/val_nusc_tracking.py): SimTrack keeps NO coasting memory. Each frame renders ONLY the previous frame's output into a prev heatmap + ID map, averaged with the current heatmap ((batch_hm+prev_hm)/2) to continue IDs. No max_age. => one missed frame kills the ID; a spoofed detection propagates via the averaging. So it has LESS track memory than CenterPoint+tracker (which has max_age coasting). Note: the 10-sweep input is point-level short-term memory (~0.5 s), so spoofed points persist ~0.5 s even though track state lasts ~1 frame.
Implication for the metric: JDT3D's "~3 s delayed erasure" will NOT carry over to SimTrack (expect immediate break or self-sustaining ghost). Generalize the erasure metric to "a GT VRU loses its track and does not recover within N s", then report WHEN per model (SimTrack immediate, JDT3D ~3 s late). Timebox: if SimTrack isn't reproducing ref AMOTA (~0.61) within a few days, ship Paper 1 with JDT3D + CenterPoint+tracker and leave SimTrack as future work.
Next: build SimTrack on the x86 box, run simtrack_pillar.pth on nuScenes val, confirm AMOTA ~0.61.

## Step 65 — Paper 1 restructured into Overleaf/git project; now the canonical source [2026-10-28]
Split the monolithic paper1_body.tex into an Overleaf-style project at claude-output/paper1_overleaf/: main.tex (USENIX template, \input per section, \graphicspath{{figures/}}), sections/*.tex (abstract, introduction, background, attack, evaluation, architecture, safety, residual, defense, related, discussion, conclusion, ethics, openscience), figures/*.pdf (14), references.tex (thebibliography, no BibTeX). Compiles via pdflatex to 16 pages, byte-identical layout to the old paper1_usenix build.
Git: repo root = paper1_overleaf/, branch main, pushed to private GitHub a-basyouni/AfterTheAttackEnds (origin). .gitignore keeps figures/*.pdf, drops aux + compiled main.pdf. Overleaf project "AfterTheAttackEnds" exists (zip upload); Overleaf git/GitHub sync is premium (user on free plan) so Overleaf is optional, local pdflatex is the build path.
**USER DECISION: claude-output/paper1_overleaf/ is now the PRIMARY/canonical Paper 1 folder. All future paper edits go there; the old claude-output/paper1/ is DEPRECATED — do not edit it.** Memory recorded (usinex-paper1-canonical-source). Note: the 4 citation additions from today (AlphaTrack, 3D DetecTrack, TrackFormer, DETR) were made in the old paper1/ before the split and ARE included in the split (related.tex / background.tex / references.tex carry them).

## Step 66 — exp_25 SPEC: suppression-mechanism probe (self-attention causal cut) [PLANNED, 2026-10-29]
Goal: prove the persistent erasure on CLEAN follow frames is caused by the attacker-corrupted carried TRACK query suppressing the fresh PROPOSAL query inside the decoder's self-attention — not by any residue in the LiDAR. Turns the paper's "temporal confusion" from a cited hypothesis into a measured, causal result. Extends exp_24 (which showed the dense_heatmap SEED is unaffected → attack acts downstream in the decoder/suppression).

**Hypotheses.**
- H1 (zombie suppression): on a clean follow frame where the victim is erased, a proposal query near the victim exists and would clear tau, but is pushed below tau by self-attention from the corrupted carried track query. Masking that track query out of self-attention restores the proposal query's score above tau.
- H2 (path split): classify each erased victim-frame as Path A (zombie: corrupted track query still present, score >= tau_pass, actively suppressing) vs Path B (pruned: track query already dropped; failure is slow re-birth = JDT3D's admitted new-track-init bottleneck).

**Verified code facts (this session).**
- Merge: trackers/JDT3D.py:315 `Instances.cat([empty_track_instances, prev_active_track_instances])` (inference) / :259 (other path) → combined set order = [PROPOSAL 0:Np ; TRACK Np:]. query_feats → head `query_targets`.
- Self-attn = vanilla `MultiheadAttention` (configs/_base_/models/jdt3d.py:170-176), operation_order ('self_attn','norm','cross_attn','norm','ffn','norm') (:184), num_layers=1 → ONE self_attn round (no cross-layer confound). Cross-attn = `PETRMultiheadAttention` to BEV memory (the attack entry point).
- NO self-attn mask today: utils/petr_tracker_transformer.py:37-45 calls decoder with only `key_padding_mask=mask` (masks BEV memory for cross-attn); no `attn_masks` for self_attn. So suppression is purely learned, and the mask is ADDED by us, not fought.
- target is seq-first [num_query, bs, dim] → self-attn attn_mask shape [num_query, num_query]. head score_threshold=0.0 so raw per-query sigmoid cls scores are available pre-coder (bevfusion_tracking_head.py outs_dec → cls branch).

**Setup / reuse.** exp_24 monkeypatch infra; reproduce audited erasure (deterministic seed sha256(0|scene|vid|best_pidx), best placement idx). Victim set = exp_23 audited 21; victim XY matching = exp_31 matcher (2 m). Machine = GB10. tau_pass = 0.4.

**Instrumentation (per clean follow frame of an erased victim).**
1. Victim track-query index: match reference_points[Np:] to victim clean-k0 XY (<2 m); record obj_idx i*.
2. Nearest proposal query index j*: among reference_points[0:Np], nearest to victim XY.
3. Normal attacked forward: record s_tq (victim track-query score) and s_pq_full (proposal j* score).
4. CAUSAL CUT: re-run same frame with a self-attn attn_mask that blocks query i* as a KEY (column i* = -inf) so no query can attend to the corrupted track query; keep its own row valid (no NaN). Record s_pq_cut.
5. Sanity control: also try slot-removal of i* (drop the query) — should agree qualitatively; prefer attn_mask to avoid reference-point/positional re-indexing artifacts.

**Metrics (pooled + per-victim over clean follow frames).**
- Delta_s = s_pq_cut - s_pq_full.
- Recovery rate = frac(frames with s_pq_full < tau AND s_pq_cut >= tau) = "suppression proven, clean frame".
- Path split = frac(s_tq >= tau_pass) [A, zombie] vs frac(s_tq < tau_pass) [B, pruned]; for B report s_pq_full (is the seed even firing — ties to exp_24).
- Headline = recovery rate + median Delta_s.

**Controls / rigor (pre-empt reviewer).**
- Negative control: on a NON-erased tracked victim, the cut must NOT materially raise its proposal query (guards against the mask trivially inflating scores).
- Clean-pass contrast: on an un-attacked run, verify normal handoff (track query tracks correctly).
- attn_mask column-only block, keep diagonal valid; confirm mmcv MultiheadAttention mask semantics (seq-first [L,L], -inf vs bool).
- Sensitivity: victim-match radius 2->8 m (exp_31 showed <=1 count change); nearest-proposal k=1..3; report n_victims/n_frames.

**Decision gate.** Run scene-0100 (n=1 pipeline proof) FIRST. If the cut restores s_pq above tau there -> scale to the 21-set for the headline. If NOT (proposal absent or cut doesn't help) -> Path B dominant -> reframe as "death + failed re-birth" and pivot to exp #3 (causal re-init: lower proposal birth threshold / inject fresh query, measure recovery). Either outcome is a usable finding.

**Outputs (conventions).** Script implementation/scripts/exp_25_suppression_probe.py; table results/tables/exp25_suppression_probe/summary_<stamp>.json (rows: scene,vid,frame,s_tq,s_pq_full,s_pq_cut,path,matched + aggregate); optional figure (before/after scatter of s_pq_full vs s_pq_cut with tau line) -> candidate for paper1_overleaf/figures/ PENDING user. Canonical paper = claude-output/paper1_overleaf/ (Step 65). NOT added to the paper until run + user approval.

**Claim if it lands.** "On fully clean follow frames, removing the attacker-corrupted track query from the decoder's self-attention restores the victim's detection — proving the persistent erasure is caused by query-level suppression (temporal confusion), not by residue in the sensor data." Pairs with: authors' own admission that new-track initialization is JDT3D's bottleneck (video 4:24-4:36), which explains Path B persistence.

## Step 66b — CORRECTION to Step 66 (exp_25 name collision) [2026-10-29]
scripts/exp_25_postdecoder_probe.py ALREADY EXISTS and implements the READ half of the Step-66 suppression probe: it hooks frame_summarization and reads per-query POST-DECODER scores BEFORE the tau=0.4 filter, for the CARRIED (hijacked) query vs the NEWBORN (proposal) query at the erased victim, on clean follow frames. So "does the fresh proposal query clear tau but get filtered" is already instrumented. (Need to check whether it has been RUN — no results/tables/exp25* dir seen as of 2026-10-29.) Therefore: the Step-66 self-attention CAUSAL-CUT probe is renamed **exp_26** (not exp_25). Its NOVEL contribution over exp_25_postdecoder is the causal test: mask the corrupted carried query OUT of self-attention (attn_mask column=-inf) and re-measure the newborn score — if it rises above tau, suppression is proven causal, not just correlated. First inspect exp_25_postdecoder's outputs (if any) before building exp_26; exp_25 may already settle Path A vs B (zombie-suppression vs failed-rebirth) by itself.

## Step 67 — exp_34 SPEC + PREVIEW: cue-strength dose-response (Experiment #2) [2026-10-29]
Goal: operationalize the authors' "temporal info helps detect objects with WEAK visual cues" (video 0:21-0:25) as an attacker-effectiveness result — show a victim's PHYSICAL, attacker-observable sparsity (range, point count) predicts both erasability and persistence. Goes beyond the paper's existing confidence BANDS (exp23 by_band) by adding range/points axes and a continuous model. NO model passes: pure CSV join (range/score/persistence) + one cheap CPU point-count recompute (optional).

**Data sources (exact).**
- Audited per-victim outcomes: results/tables/exp23_oracle_audit/victims_20261020_015306.csv — cols: scene,victim,vclass,clean_score,sel_erased,sel_frames,heldout_rate,held_s1..s8 (75 rows; sel_erased sums to 21 = the 28% headline).
- Geometry: results/tables/exp06_jdt3d_optimized_attack/victims_20261020_015306.csv — cols incl victim_range_m, best_after_delta_min, best_distance_m/angle/yaw. Join on (scene,victim).
- Optional NEW physical axis (points-on-object): reuse exp_33_decoy_budget.py per-victim point-counting (10-sweep stacked points in the victim box) but DUMP PER VICTIM instead of the mean. CPU only, reads nuScenes on GB10, no model.

**PREVIEW RESULT (computed 2026-10-29 from the two CSVs above, n=75, 21 erased):**
- Erasure by RANGE: <=10 m 0% (n=10); 10-20 m 8% (26); 20-30 m 45% (20); >30 m 53% (19). Monotonic.
- Erasure by CLEAN SCORE: <=0.5 100%(n=1); 0.5-0.7 64%(28); 0.7-0.9 9%(23); >0.9 0%(23). (= existing band table, reconfirmed.)
- corr(erased,range)=+0.47; corr(erased,score)=-0.72; corr(range,score)=-0.56 (collinear, expected).
- Erased victims: median range 28.4 m, median persistence 2 frames.
=> Clear dose-response: far/sparse (weak-cue) victims are far more erasable. An attacker can pick targets from GEOMETRY ALONE (range), without querying the model — a stronger, more actionable claim than the model-internal confidence band.

**Analysis plan.**
1. Dose-response curves: erasure rate (and median persistence sel_frames among erased) vs range bins; vs point-count bins; confidence bins for completeness.
2. Continuous model: logistic regression sel_erased ~ clean_score + range (+ points + class); report coefficients, AUC, and a smooth P(erase) curve. Report collinearity (range~score=-0.56) honestly — the point is the MECHANISM (cue strength), not disentangling proxies.
3. Persistence model: among erased, sel_frames vs range/points (weaker cue -> longer erased?).
4. Attacker-observability framing: range & point-count are observable without model access -> black-box target selection from geometry.

**Outputs (conventions).** Script scripts/exp_34_cue_dose_response.py; table results/tables/exp34_cue_dose_response/summary_<stamp>.json + per-victim joined csv; figure via reclat/figstyle.py (usetex, red/grey, 9pt per figure-style memory) -> results/figures/, candidate fig for claude-output/paper1_overleaf/figures/ (dose-response: erasure% vs range with n per bin + logistic curve) PENDING user. Canonical paper = paper1_overleaf (Step 65). NOT added until user approves.

**Caveats for reviewer.** n=75 (21 erased) small -> report CIs, treat logistic as descriptive. range/score/points collinear -> frame as one "cue-strength" construct, not independent predictors. Range is ego-relative; note it. Points-on-object recompute must match the victim box used in exp06/exp23 selection.

**Status.** #2a (range/score/persistence dose-response + logistic) runnable NOW anywhere from the two CSVs — core result already previewed above. #2b (point-count axis) needs GB10 (nuScenes) but no model.

## Step 68 — exp_34 EXECUTED: cue-strength dose-response + black-box selection [2026-10-29]
Ran scripts/exp_34_cue_dose_response.py (no model passes; join of exp23 audited + exp06 geometry, n=75, 21 erased).
**Results:**
- Erasure by RANGE: <=10 m 0% (n=10, CI[0,28]); 10-20 m 8% (26, [2,24]); 20-30 m 45% (20, [26,66]); >30 m 53% (19, [32,73]). Monotonic dose-response.
- Correlations: erased~range +0.466, erased~score -0.720, range~score -0.556 (collinear).
- Logistic: P(erase)=50% at range 33.1 m. AUC range-only 0.795 (ATTACKER-OBSERVABLE), AUC score-only 0.946 (model-internal).
- **Black-box target selection (headline framing):** picking victims by range alone, range>=25 m -> 30 victims, 53% erased, captures 76% of all erasable victims. No model query needed.
Outputs: results/tables/exp34_cue_dose_response/summary_20261029_233015.json + victims_joined_*.csv; results/figures/exp34_cue_dose_response/{cue_dose,blackbox_select}_20261029_233015.{pdf,png}. House style (figstyle, usetex, red/grey, Wilson 95% CIs) verified by eye.
**Assessment:** SUPPORTING result, not headline. Range (observable) predicts erasure (AUC 0.795) but less than model-internal confidence (0.946), and the two are collinear (one weak-cue construct). Value = (1) mechanistic explanation of VRU concentration via "weak visual cues", (2) black-box geometry-only target selection = threat-model contribution the confidence band can't make. Weaknesses: small n (Wilson CIs wide), correlational not causal (the causal/mechanism result is exp_26 suppression probe). 
**Paper status:** candidate figure for claude-output/paper1_overleaf/figures/ (canonical, Step 65) PENDING user decision; NOT added. Prioritize exp_26 (suppression causal-cut) as the stronger/causal result; check exp_25_postdecoder_probe outputs first (Step 66b).

## Step 69 — black-box figure promoted to Paper 1 + exp_25 mined (mechanism reframed) [2026-10-29]
**(a) Figure promoted.** Copied exp_34 black-box figure -> claude-output/paper1_overleaf/figures/fig_blackbox_select.pdf; added subsection "Targets are selectable from geometry alone" (sec:blackbox) + Figure (fig:blackbox) to sections/evaluation.tex (after class-specificity, before spoofer-capability). Honest framing: range is an attacker-OBSERVABLE proxy for the weak-cue vulnerability (collinear with confidence r=-0.56, AUC 0.80 vs 0.95); threat-model value = geometry-only target selection (pick range>=25 m -> 53% erased, 76% of all erasable captured, no model query). main.tex compiles 0 errors, 16 pp. NOT yet committed to git.

**(b) exp_25_postdecoder_probe MINED (2 runs, 18 victims incl scene-0100/0553/0916).** ROBUST FINDING: on EVERY follow frame of EVERY victim, n_newborn_near = 0 — no fresh proposal/newborn query is ever generated within 2 m of the victim (newborn_clears_tau = 0 for all 18; newborn_vru_max all None), even on frames where the victim IS still tracked (e.g. scene-0916 f178 out=0.52, n_newborn=0). => the victim is a TEMPORAL-ONLY object: it is sustained solely by its carried track query, never by independent per-frame detection. Once the attack corrupts/kills that carried query, there is NO fresh detection available to recover it -> this is why erasure persists.
MEASUREMENT BUG to note: carried_vru = carried_any = 0.5 EXACTLY on every frame/scene regardless of tracked-vs-erased -> uninformative artifact (sigmoid(0)=0.5, likely empty/uninit query slots), NOT a real hijacked-query score. Cannot be used to claim hijack-vs-removal; exp_25 would need a fix (read the actual victim carried query's logit) for that detail. The n_newborn_near=0 finding is independent of this bug and stands.

**CORRECTS exp_24/Step-59 hypothesis:** the attack does NOT act by a corrupted carried query SUPPRESSING a fresh newborn in self-attention — there is NO newborn near the victim to suppress. exp_24 (heatmap response at victim present but WEAK, prob 0.18-0.44) + exp_25 (no proposal query born there) = the victim's weak heatmap peak is not selected among top-K proposals, so fresh detection never initiates. Consistent with authors' "difficulty initializing new tracks" and "weak visual cues", and with exp_34 (range/weak-cue -> erasable).

**PLAN PIVOT:** DEPRIORITIZE exp_26 (self-attention causal cut) — its premise (a newborn to un-suppress) is contradicted by exp_25. Decisive next = **Experiment #3 / exp_26-new (causal re-init / force-newborn):** on clean follow frames, inject a proposal query at the victim's heatmap cell (or lower the top-K peak-selection floor so the weak victim peak is included) and measure recovery. YES recovers -> cause is birth-starvation; intrinsic defense = guarantee a proposal query per above-floor heatmap response. NO recovery -> fresh detection genuinely cannot recover the victim -> redundancy (2nd sensor) is the only fix, reinforcing the paper's redundancy conclusion. Either outcome is publishable. Needs GB10.
**Paper use:** the temporal-only mechanism (exp_24+exp_25) is a strong, already-measured candidate for the §residual "why clean-frame residual persists" paragraph — arguably stronger than the black-box figure. PENDING user decision; not yet written into the paper.

## Step 70 — exp_25 BUG FIXED + mechanism corrected; exp_35 (force-newborn) spec [2026-10-29]
**BUG FIX (scripts/exp_25_postdecoder_probe.py).** Root cause: in inference, Cam3DTracker.frame_summarization (JDT3D) copies decoded values into ti.logits/ti.bboxes ONLY for above-threshold (active) queries; the true per-query post-decoder values for ALL queries live in ti.cache_logits / ti.cache_scores / ti.cache_bboxes / ti.cache_reference_points. The probe read ti.logits/ti.bboxes, so below-threshold queries (the erased victim!) read logit 0 -> sigmoid 0.5 and had stale positions. Fixed wrapped_fs to read cache_* fields.
**CORRECTED RESULT (3-scene re-run 20261029_235402; full 18-scene run launched).** The 0.5 artifact is gone; carried_vru now tracks out_score, and newborn_vru is non-null:
- scene-0553 erased frames: out=0.00, carried 0.28-0.38, newborn 0.10-0.14; tracked frames out 0.44-0.46, carried 0.44-0.46.
- scene-0916: tracked out 0.44-0.52 carried 0.44-0.52 newborn 0.14-0.25; erased out 0.00 carried 0.36-0.40 newborn 0.12-0.13.
- newborn_clears_tau = 0 for all 3 victims (newborn_vru_max 0.13-0.16).
**=> MECHANISM CORRECTED (overturns Step 69's "no newborn / temporal-only" reading, which was the bug).** The fresh proposal query at the victim IS present but WEAK (~0.1-0.25, always < tau=0.4), so it never reports the object alone. The victim is reported via its CARRIED query (~0.45-0.52); the carried query supplies the confidence MARGIN that lifts a weakly-detected object over threshold. The attack SUPPRESSES the carried query below tau (~0.3-0.4) -- removal, not hijack -- and the weak fresh query (~0.2) cannot recover it. Reframed "temporal-only" -> "temporal-DEPENDENT". Matches MATH_FOUNDATION margin result (erased iff Delta_s < -m_t).
**PAPER UPDATED:** sections/residual.tex paragraph rewritten to the corrected numbers (fresh ~0.1-0.25 < tau; carried ~0.45-0.52; attacked ~0.3-0.4). main.tex compiles 16 pp. NOT yet committed. (The earlier committed version bfa353f had the incorrect "no newborn" claim -- superseded.)

## Step 71 — exp_35 SPEC: force-newborn / causal re-init (Experiment #3) [PLANNED]
Goal: given the corrected mechanism (fresh query present but sub-tau; carried query corrupted), test whether the victim is RECOVERABLE on clean follow frames by strengthening the independent (fresh) route -- i.e. is the erasure fixable intrinsically, or only by redundancy? Decisive for the defense story.
Interventions (clean follow frames, attacked carried state; reuse exp_25 infra + cache_* reads):
  (1) tau-sweep: lower the reporting threshold tau and measure victim recovery vs the false-positive cost (new phantom tracks). The fresh query sits ~0.2, so recovery needs tau<=~0.2 -- measure the FP explosion that implies.
  (2) force-newborn: inject/duplicate a proposal query AT the victim's heatmap cell (bypass top-K peal selection) and/or boost its logit; does a clean box emerge >= tau? If even a forced fresh query stays < tau, fresh detection genuinely cannot carry the object.
  (3) carried-restore control: replace the corrupted carried query with its clean-pass counterpart -> should recover (sanity that the carried query is the locus).
Outcomes: recoverable by (1)/(2) at acceptable FP -> intrinsic defense viable (guarantee/boost fresh detection or adaptive tau); NOT recoverable -> fresh detection insufficient -> redundancy (2nd sensor) is the only fix, reinforcing the paper. Either way publishable.
Outputs: scripts/exp_35_force_newborn.py; results/tables/exp35_force_newborn/; optional figure (recovery vs tau with FP cost). Needs GB10. NOT in paper until run + user approval.

## Step 72 — exp_25 full 18-victim aggregate (mechanism confirmed) [2026-10-30]
Full run summary_20261030_000120.json (18 victims, 108 decoder frames; 39 erased, 69 tracked):
- newborn_clears_tau = 0 for ALL 18 victims -> the fresh proposal query NEVER clears tau=0.4 on any erased frame. newborn_vru_max per victim: min 0.030, median 0.154, max 0.396. Fresh >= 0.4 on only 3/108 frames overall (none on erased frames).
- Erased frames: carried_vru median 0.382, max 0.399 (all < tau); 30/39 in [0.3,0.4) = margin-removal signature. newborn median 0.144. out_score max 0.000.
- Tracked frames: carried_vru median 0.524 (up to 0.769); newborn median 0.137 (still weak even when tracked).
=> Uniform confirmation of the temporal-DEPENDENT mechanism: fresh route insufficient everywhere (never clears tau on erased frames, 0/18), carried query is the reporting mechanism and supplies the margin, attack drops it just below tau. Matches MATH_FOUNDATION margin result. §residual updated to these aggregate numbers (18 victims; fresh median 0.15 never clearing tau; carried 0.52 tracked / 0.38 erased, 30/39 in [0.3,0.4)) and committed+pushed.
ASSESSMENT: strong OBSERVATIONAL mechanism result (n=18 uniform). Still observational -> exp_35 (Step 71: carried-restore control + force-newborn + tau-sweep) would upgrade to causal. Open rigor item: confirm the carried query sits at the victim (not the ~1.5 m decoy) to firmly call it removal-not-hijack.

## Step 73 — Narrative sections propagated with exp_34 + exp_25 results [2026-10-30]
Swept abstract->conclusion for consistency with the two new body results (sec:blackbox black-box selection, sec:residual temporal-dependent mechanism). No contradictions found. Edits:
- Abstract: added the persistence-cause sentence (sparse victim detected too weakly per frame -> depends on carried query to clear threshold -> suppressing it, nothing fresh recovers it).
- Intro/contributions: threat-model bullet += geometry-only target selection (range predicts erasability; >25 m -> 53%, sec:blackbox). Evidence bullet += decoder-probe mechanism (per-frame detection below threshold; carried query is sole reporter; sec:residual).
- Discussion: added direct mechanism characterization (temporal-dependent + range-selectable), flagged it as OBSERVATIONAL, and added the causal intervention (restore carried query / strengthen fresh route = exp_35) to the future-work list.
- Conclusion: added the mechanism clause (erased users detected too weakly per frame to be reported without the carried query).
main.tex compiles 0 errors, 17 pp (was 16). Left "hijack" terminology as-is (hijack-vs-removal is an unresolved rigor item; exp_25 leans removal/suppression but not confirmed carried-at-victim). NOT yet committed.

## Step 74 — Reviewer cleanup pass (V10 -> V11) [2026-10-30]
Addressed two LLM reviews of V10. Edits (all wording/consistency, no new experiments):
- **#1 (critical, live contradiction):** defense.tex §8.2 still carried the PRE-exp25-bugfix claim ("no newborn query within 2 m / places no detection at all"), contradicting the corrected §residual. Rewrote to the corrected finding (a newborn query IS present but weak, median ~0.15, never clears tau, 0/18) and renamed heading "No intrinsic signal survives at the victim" -> "The proposal branch supplies no usable recovery candidate". (My earlier exp_25 fix updated §residual but missed this duplicate in §defense.)
- **#2:** discussion.tex causal-intervention contradiction (introduced in Step 73): the clean-state swap (§sec:causal, 15/15, 0.0 frames) ALREADY establishes carried-state causation; rewrote so only the finer fresh-route intervention is future work.
- **#3:** black-box overclaim. intro contributions + §blackbox: softened "geometry alone, no model access" -> "range-based targeting heuristic observed in our sample"; stated the 25 m cutoff is post-hoc and the per-victim decoy PLACEMENT still uses the oracle search (selection is model-free, placement is not).
- **#4:** denominator conflation. §gteligible used "17%" for BOTH the held-out track rate and the 9/54 GT-supported rate; changed the GT-supported rate to 16.7% everywhere and added an explicit note that it differs from the 17% held-out rate (different denominators, close by coincidence). Removed "essentially the held-out rate".
- **#5:** point budget. "median 75 (max 752) sits an order of magnitude below" -> median 75 ~order of magnitude below, 752 max stays within demonstrated counts (max is NOT an order of magnitude below ~1000).
- **#6:** abstract planner wording -> "injecting a blackout set to the attack's persistence duration turns a safe pass into a collision" (conditional, matches §safety Option A).
- **#8:** §residual sample description -> "(18 victims, one per scene, a subset of the 21 erased tracks; 108 frames probed, 39 erased)"; mirrored in §defense.
- **#7:** already satisfied — no literal "undetectable" in the paper; it already says "below the benign mean"; temporal-support already heavily caveated as a preliminary ablation.
DEFERRED/JUDGMENT: left "physically-constrained" terminology (reviewer #5a) as-is — it accurately describes the ray-constrained sensor model and §phys already states the decoys were not fired on hardware; renaming throughout (incl. related work) is a large ripple for a subjective point. Not adding the 16.7% real-object rate to the abstract (Review 2 cautions against the 17%/16.7% confusion; abstract keeps 28%/17% held-out, correctly labeled).
main.tex compiles 0 errors, 0 undefined refs, 17 pp. NOTE: USENIX '27 body limit is 13 pp (excl refs/appendix) -- need to check body-only count under the official template before submission.

## Step 75 — exp_35 built + run (carried-restore + hijack/removal + tau-sweep); causal parts added to paper [2026-10-30]
Built scripts/exp_35_restore_tausweep.py (reuses exp_25 scaffolding + cache_* reads). Full 18-victim run summary_20261030_004041.json (39 erased frames):
- **CARRIED-RESTORE (victim-specific, causal):** restoring ONLY the victim's carried query (query_feats/embeds/reference_points) to its clean value recovers the victim in **31/37 = 84%** of erased frames (2 not-applicable = query pruned). Lower bound (did not restore motion/history fields). Isolates the victim's OWN query as the locus, finer than the whole-state §5.1 swap. Smoke test scene-0100 = 5/5.
- **HIJACK vs REMOVAL (settles rigor item):** victim's carried query survives on 95% of erased frames (pruned 5%); where it survives it stays AT the victim (median 0.153 m vs 2.395 m to decoy; 89% closer to victim, 11% closer to decoy), re-scored just below tau (median 0.39). => predominantly REMOVAL/suppression-in-place, small hijack minority. Consistent with MATH_FOUNDATION removal>>hijack.
- **TAU-SWEEP (HELD for user decision):** over erased frames, victim recovery vs lowered tau and FP cost (total tracks). tau0.40 10% / tau0.38 54% (+1.9 tracks) / tau0.36 74% (+3.1) / tau0.30 85% (+7.2) / tau0.20 95% (+21.7) / tau0.16 100% (+37). Half recover at a small tau cut, full population needs tau~0.16 at a steep FP cost. NUANCED (touches defense narrative: a lower-tau internal knob partially recovers at a precision cost) -> not auto-added; reported to user.
**PAPER (user pre-authorized adding only clear strengtheners):** added the carried-restore + removal paragraph to §residual (observational -> CAUSAL; exactly the reviewer-requested confirmation). build.sh OK, 17 pp, 0 undefined refs, committed+pushed 4c38f3b. tau-sweep NOT added. "hijack" terminology left as-is paper-wide (now characterized as predominantly removal in §residual) -> flagged for user whether to rename globally.
Outputs: results/tables/exp35_restore_tausweep/summary_20261030_004041.json (+ smoke 003258). Nothing running.

## Step 76 — exp_36: consistency-restore gate audit -> BUGGY impl; corrected gate recovers 67% [2026-10-30]
Built scripts/exp_36_consistency_gate_audit.py. Reproduces the attack on the 18 erased victims; runs the clean follow frames under 3 gate configs (none / stock=ti.bboxes+ti.labels / corrected=cache_bboxes+cache_logits). Decisive investigation of the reviewer tension (why consistency-restore fails) + the earlier "stale position" hunch.
**FINDINGS (18 victims, 39 erased frames):**
- Recovery: none 0/39, stock 0/39, **corrected 26/39 = 67%** (12/18 victims fully 6/6; several 4-5/6; scene-1064 0/6 = the known PHANTOM bicycle, nearest GT 53 m).
- **The shipped consistency_gate reads STALE fields.** _consistency_restore uses ti.bboxes AND ti.labels, which frame_summarization refreshes ONLY for above-threshold (active) queries -> for the suppressed victim they are stale (same bug class as exp_25). The current decode (cache_bboxes/cache_logits) correctly localizes (0.15 m) and classifies (motorcycle/bicycle, victim-class score ~0.388 ~= max-class) the victim on clean follow frames, with fresh points present.
- **Class flip is RARE (2.7%), NOT the mechanism.** (Earlier scene-0100-only "class flip to car" was an OUTLIER; the stock-gate debug showed label=0 only because it reads stale ti.labels. The current decode keeps the correct class.) Dominant mechanism = SCORE SUPPRESSION: query at victim, correct class, score pushed to ~0.388 just below tau=0.4.
**IMPLICATION (potential central-conclusion change):** the paper's "consistency-restore produces no reduction / no internal fix works -> redundancy is the only mitigation" was tested on the BUGGY gate. A corrected gate ("trust the current geometry: object physically present with right class -> restore the suppressed query") recovers 67% intrinsically, NO 2nd model. Possibly adaptive-robust (attacker cannot remove the victim's points on the clean post-attack frames). Also the §29-31 explanation ("restored box lands away from the victim / regressed position") is WRONG -- the current-decode box is AT the victim; the shipped gate just read a stale one.
**DECISIVE OPEN ITEM (not done):** clean-data COST of the corrected gate -- does "trust points over crashed score" flood false positives / tank AMOTA on clean full-val? If low -> a genuine intrinsic defense that beats redundancy; if high -> same precision cost as redundancy but intrinsic. This (exp_37) is required before any defense-section reframe.
**PAPER: UNTOUCHED per user instruction.** Nothing committed. exp_35 causal additions remain (4c38f3b). Also retracted my own premature "class flip is the mechanism" interim claim (scene-0100 over-generalization). Outputs: results/tables/exp36_consistency_gate_audit/summary_20261030_084335.json (+ earlier 083043 stale-label, 081619 smoke).

## Step 77 — exp_37: corrected consistency gate CLEAN-DATA COST (decisive) [2026-10-30]
Built scripts/exp_37_gate_clean_cost.py. Ran the CORRECTED consistency gate (cache_bboxes+cache_logits) on 15 CLEAN val scenes (no attack, 582 key frames ~ the paper's 584 subset); recorded every track the gate restores and matched each to GT within 2 m same-class.
**RESULT (15 scenes, 582 frames):** restorations 4.53/frame; TP fraction 0.246; **FP/frame 3.41** (TP 649 / FP 1986). **VRU: 890 restorations, 9 TP, 881 FP -> TP fraction 0.01 (1%), 1.51 FP/frame.** (2-scene smoke was consistent: 2.68 FP/frame, VRU 0% TP.) cg_radius 1.6, cg_min_pts 6, record_threshold 0.4.
**CONCLUSION (investigation complete):** the corrected gate recovers 67% of attack-erased victims (exp_36) but at a PRECISION COLLAPSE on clean data -- 3.41 FP/frame overall (vs CenterPoint 2.1, clean JDT3D 1.3), and 99% of restored two-wheelers are phantoms. The "trust the points over the crashed score" intrinsic gate cannot distinguish a suppressed real victim from a spurious low-score query -- both have points + a low score -- because it lacks an INDEPENDENT calibrated signal. => the paper's "no free internal fix -> cross-paradigm redundancy is the mitigation" conclusion HOLDS, now for a sharper, demonstrated reason.
**PAPER IMPLICATIONS (pending user; UNTOUCHED):** (1) headline defense conclusion unchanged/strengthened. (2) §defense "consistency-restore produces no reduction" was measured on a BUGGY gate (stale ti.bboxes/ti.labels) -> replace with the corrected-gate recovers-67%-but-3.4-FP/frame result. (3) §29-31 "restored box lands away from the victim / regressed position corrupted" is WRONG -> a corrected gate aims at the victim (0.15 m) but floods FPs; fix the explanation. (4) the tau-sweep now fits the same unified "recover weak signals at a precision cost" story and could go in coherently. These are a real §defense revision -> draft for user approval, do not commit.
Nothing committed; exp_35 additions remain (4c38f3b). Outputs: results/tables/exp37_gate_clean_cost/summary_*.json. Nothing running.

## Step 78 — Defense section corrected + committed (exp_36/37 folded in) [2026-10-30]
Applied 3 edits to sections/defense.tex (user-approved one at a time), committed+pushed as 2a2eb23:
1. Consistency-restore result: shipped gate reads STALE ti.bboxes/ti.labels -> "no reduction" was a broken test. Corrected gate (current decode) recovers 67% (12/18) but clean-data cost = 1.5 phantom two-wheelers/frame (99% phantom; vs JDT3D clean 1.3 VRU FP, Table tab:system) and 3.4 tracks/frame all-class -> precision collapse, not usable. (FP unit fixed: compared VRU-to-VRU after finding exp_14's table FP is two-wheeler-specific, 1.262->1.3.)
2. "Why internal fixes fail": replaced the WRONG "restored box lands away from the victim / regressed position corrupted" -> the gate aims at the victim (0.15 m) but can't separate victims from phantoms without an independent calibrated signal.
3. Threshold tuning: fixed the false "lowering tau does not reduce the residual" -> lowering tau recovers (54% at 0.38, all by 0.16) at an FP cost (24->~61 tracks/frame), same precision-cost theme.
Headline defense conclusion (no free internal fix; cross-paradigm redundancy is the mitigation) UNCHANGED and now demonstrated. main.tex 17 pp, 0 undefined refs (settles after 3 passes; build.sh does 2 -> benign page-number rerun flag). Coast-cap, support-pruning, redundancy/§system untouched.
**Investigation arc (Steps 71-78) closed:** reviewer wording tension -> exp_35 (causal: victim-specific restore 31/37, removal-not-hijack) -> exp_36 (shipped gate buggy; corrected gate recovers 67%) -> exp_37 (corrected gate clean cost = precision collapse) -> defense section corrected. Two of my own premature claims retracted en route (stale-position-fixes-it; class-flip-is-the-mechanism), each caught by the full-18 runs. Repo at 2a2eb23. Nothing running.

## Step 77 — exp_37: corrected consistency gate CLEAN-DATA COST -> not viable [2026-10-30]
scripts/exp_37_corrected_gate_cost.py on 30 clean val scenes (1191 frames). Gate OFF for stock output; corrected-gate (current decode) restorations computed per frame and matched to nuScenes GT (2 m + class).
**RESULT:** stock clean precision 0.80 / recall 0.62. Corrected-gate restorations: 5.25/frame, tp 1.20/frame, **fp 4.05/frame**, restoration precision **23%**, recall gain +4.7% abs. **VRU (two-wheelers): 31 TP vs 1770 FP restorations (~1.7% precision), recall 0.571->0.60.** (3-scene smoke matched: 21% precision, VRU 1:218.)
**VERDICT (decisive):** the corrected intrinsic consistency gate is NOT a viable defense. It recovers 67% of attacked victims (exp_36) only by flooding ~4 false tracks/frame on clean data (precision 23%; near-total collapse for VRUs), for a trivial recall gain. "Trust points over a crashed score" is unselective. => the paper's "no internal fix / redundancy is the only mitigation" conclusion SURVIVES and is STRENGTHENED (holds even against a bug-fixed gate); the reviewer loophole ("your consistency-restore was just buggy") is CLOSED.
**Thread summary (exp_35/36/37):** (1) exp_35 causal: carried-restore recovers 31/37, removal-not-hijack (COMMITTED 4c38f3b). (2) exp_36: shipped consistency gate reads STALE ti.bboxes/ti.labels (same bug class as exp_25) -> its "no reduction" result was a buggy test; corrected gate recovers 67%. (3) exp_37: but corrected gate costs ~4 FP/frame on clean data -> not viable. Mechanism confirmed = SCORE SUPPRESSION (query at victim, correct class, score ~0.388<tau), NOT class-flip (2.7%) and NOT position corruption. §29-31 "regressed position/lands away" explanation is WRONG and needs replacing.
**PAPER: UNTOUCHED per user instruction.** Outputs: results/tables/exp37_corrected_gate_cost/summary_20261030_174541.json. Nothing running.
**OPEN RISK flagged:** the support-pruning defense (_drop_unsupported, support_radius) also reads ti.bboxes -> may share the stale-fields bug; its "ineffective" result should be re-verified before finalizing the defense section.

## Step 78 — exp_38: support-pruning defense is NOT affected by the stale-fields bug [2026-10-30]
scripts/exp_38_support_pruning_audit.py, 18 victims / 39 erased frames. _drop_unsupported reads ti.bboxes (same stale-field pattern as the consistency gate), so audited stock (ti.bboxes) vs corrected (ti.cache_bboxes).
**RESULT:** still_erased = 0.897 for BOTH stock and corrected (vs 1.0 none) -> support-pruning ineffective regardless of position source. victim_dropped: stock 0.026 (stale position occasionally fails the support test), corrected 0.0 (current position always passes -- victim sits on real returns). The difference is immaterial: dropping the query does not recover the victim (fresh route too weak, exp_36). Paper's support-pruning result + explanation ("corrupted query reuses the victim's returns to pass the support test") are ROBUST (corrected version makes it exact: victim never dropped).
**SCOPE CONCLUSION:** the stale-fields bug materially affects ONLY the consistency-restore defense. Coast-cap (max_age) does not read bboxes; support-pruning reads it but outcome is unchanged. So the defense-section fix is CONTAINED to the consistency-restore paragraph + the §29-31 explanation.
**DEFENSE-SECTION FIX LIST (for user approval; paper UNTOUCHED):**
  (a) §29-31 "regressed position / box lands away from the victim" -> WRONG (box is AT the victim); replace with: shipped gate reads stale fields; even corrected it is not viable.
  (b) consistency-restore result paragraph -> strengthen with exp_36/37: shipped gate (stale fields) = no reduction; corrected gate recovers 67% of victims but floods ~4 false tracks/frame on clean data (restoration precision 23%; VRU 31 TP vs 1770 FP), trivial recall gain -> trades erasure for precision, no cross-paradigm independence.
  (c) optional: the threshold-tuning (tau-sweep) paragraph drafted earlier (lowering tau recovers the suppressed query at a precision cost).
  support-pruning + coast-cap paragraphs: UNCHANGED (verified).
Nothing running. Outputs: results/tables/exp38_support_pruning_audit/summary_20261030_180757.json.

## Step 79 — V11 reviewer pass completed (audit table + consistency + Figure 15) [2026-11-01]
Closed the two V11 reviews. Commits on paper1_overleaf: c21dc3e (per-victim decoder-probe audit table Table~7 + §residual denominator reconciliation, dropped artifact-prone obj_idx 89%/2.4m -> position-based 33/39 within 2m; verified scene-0332's 28.5m was an obj_idx-match artifact, a distant car); 60faf82 (consistency pass: black-box wording §4.5 no longer self-contradicts the threat model; "realizable"->"operationally relevant"; "one in five" relabeled as track-hypothesis reweighting; planner contribution wording; defense title "partial, ineffective, or defeated by adaptation"; table full-width; 0 undefined cites); a519847 (Figure 15 = fig:coherence: relabel "undetectable"->"below real-car floor" via plot_14; define "highly potent" numerically = below-floor 19% vs 57% detectable original; align text "benign mean"->"real-car floor"). Script edited: implementation/scripts/plot_14_coherence_tradeoff.py (label text). Paper 18 pp, builds clean. User also made own edits (table numbers, abstract "physically-modeled") in commit 0a64658. REMAINING optional: 16.7% in abstract; dev/held-out split for the 25 m cutoff. Next big item: SimTrack 2nd target (generality) on the x86 RTX 6000 Ada box.

---
## 2026-11-30 — Temporal study re-run on FULL VALIDATION (150 scenes) + separate PDF

Re-ran the entire temporal/sustained-spoofing chain on the full 150-scene val split (was earlier
samples). Orchestrated unattended via results/tables/_gpu_sjf/run_temporal_chain.sh:
exp_39 (~15h) -> gt_support -> exp_40 -> exp_41 -> exp_42(immediate+residual) -> exp_43 -> exp_44 ->
exp_45 -> exp_46. All exit 0. Code audited correct beforehand (real victim positions, stateful replay,
clean/dirty split, death=consec>=max_age) — none of the exp_47 confounds.

Pool: exp_39 = 44 two-wheelers / 30 scenes (29 GT); independent gt_support = 54 victims, 34 GT (63.0%;
moto 18/23, bike 16/31). NOT the main paper's 83-victim exp_06 pool (different selection).

Full-val headline numbers (vs original note):
- exp_39 duration GT: 10.3% @0.5s -> ~24% ceiling @2s (IDENTICAL to note).
- exp_40 periodic: tracks pulse count not period, leverage flat ~0.23-0.36, GT erase 8-19% (negative).
- exp_41 moving campaign GT death (reused placement): N9 moving 14%, fixed 17%; takes off at N=7.
- exp_42 per-pulse GT death: continuous(P1) immediate 26% (9/34); P2/P3 = 0% GT (periodic can't be rescued).
- exp_43/44 density floor GT death: M=1 3% -> M=10 18% monotonic; mean run 0.97->2.68.
- exp_45 duty-cycle GT death: continuous 15% -> 3on3off 3% -> 0%; erase barely moves (56%->35-38%). Dominated.
- exp_46 new-ID (n=34): no_switch 29, mid_track_switch 3, neighbour_mismatch 2, death_rebirth 0 (identical).
- Part A (N=1 persistence): GT median 2 frames, 0% >=3 (~1s real blackout); phantom 50% >=3 (the 3s tail is phantom-driven).

Headline continuous-death depends on attack sophistication: reused placement ~14-17%, single opt ~15%,
per-pulse re-search ~26%. All mechanism conclusions reproduce; rates a few points lower than the sample note.

PDF: claude-output/temporal_experiments_fullval/temporal_experiments_fullval.tex (5pp, table-complete, NO figures yet).
Extraction: scratchpad/extract_temporal.py. Latest outputs: *_2026112[89]* / *_20261130_* timestamps.

---
## 2026-11-30 — Section 8 provenance audit and reruns

Audit: threshold-lowering numbers were from 20261030_004041 (18 victims, 39 frames); adaptive attack (Oct 17)
and 0.608 AMOTA are max_age=2 while 30.6%/20.5% are max_age=3; hybrid never run under attack (exp_07 is
CenterPoint's own victims, no score cutoff; exp_14 clean only); exp_27/33 on the old 21-victim pool.
defense.tex: threshold paragraph moved to exp_35 20261128_095815, unsupported "not all false" sentence removed.
New exp_48_hybrid_under_attack.py (83 victims x 39 placements, exp_23 seeding). Edited exp_10 (--max-age,
--victims-csv, per-placement seeding), exp_14 (--all-val, three CP thresholds), exp_27/33 (Nov 28-victim pool;
exp_33 template seed made deterministic). Smoke test of exp_48 (1 scene): audit_mismatch empty.
Chain: results/tables/_gpu_sjf/run_sec8_chain.sh, started 16:19. Results pending.

### Section 8 reruns, finished so far (2026-11-30)
- exp_48 (20261130_161949, 83 victims x 39 placements, 0 mismatches with exp_23): JDT3D-erased 28/83 (GT-supported 9/53).
  Hybrid erased at tau_CP 0.2/0.3/0.4: all 17/21/24, GT 0/3/5; adaptive = fixed for every victim.
  CenterPoint misses GT victims on >=1 clean follow frame: 12/17/20 of 53. Dirty-window hybrid loss, GT: 15/15/16 vs JDT3D 17.
  => "hybrid: none" (tab:system) is not supported. It holds only for GT victims at tau_CP=0.2.
- exp_14 --all-val (150 scenes, 5852 frames): JDT3D P .310 R .640 FP 1.163; hybrid 0.2: .095/.727/5.68,
  0.3: .181/.689/2.55, 0.4: .251/.664/1.62; 376+195=571 ms. GT here is not range- or point-filtered.
- exp_33 (28 victims): per sweep 66.5 vs 59.9, unique voxels 194 vs 60. exp_27: persisting .090 (n=6010), entering .169 (n=12).
- exp_10 (max_age=3) running, AMOTA max_age=3 queued, exp_49_fusion_rules.py (OR vs AND, all classes) queued in run_sec8b.sh.
  exp_49 smoke (1 scene) ran end to end; its 20261130_2131 outputs are smoke only, do not cite.

### 2026-11-30 — duration and redundancy wording pass (paper1_overleaf)
3 s kept for tracked objects (abstract, intro, conclusion); 0.5-1.5 s added for confirmed real two-wheelers (exp_48: real 1-3 frames,
median 1; every longer erasure unmatched). Added 17.0% and held-out 11.6% real-object rates. "phantom" -> "unmatched" in evaluation.
Filmstrip replaced (scene-0100 1-3010 has no two-wheeler GT within 14.6 m) by scene-0969 1-6527 (real, 0.07 m, 3 frames, pidx 0, decoy at
victim): viz_01 gained --victim. Evaluation match-distance text corrected (one unmatched at 3.35 m, 53 to 54). Safety reworded as a duration
sensitivity. Hybrid claims and tab:system moved to exp_48 + exp_14 all-val. Conclusion "hijack corrupts comprehensively" removed.
Not yet: 8.1 max_age, 8.3 numbers/figure, fusion rule (exp_49). 17% vs 23.2% held-out and 12% leftovers in evaluation.tex flagged, unfixed.

### 2026-12-01 — max_age=3 jobs
Chain stopped 2026-11-30 22:31 at user request (exp_49 too). User then chose option (a), max_age=3 throughout.
AMOTA max_age=3 DONE 00:03: 0.6127 (stock 0.6226, drop 0.0099; motorcycle 0.6128, bicycle 0.4024).
exp_10 never started: first an unquoted path (exit 2), then the waiter's pgrep matched its own parent shell and hung ~9.6 h.
Relaunched 2026-12-01 directly on exp10_erased_pool.csv (28 erased victims). exp_49 remains stopped.

### 2026-12-01 — BUG: max_age leaks between configs (exp_09, exp_10)
set_cfg({}) set trk.max_age=None, which does not restore rt.max_age_since_update (reset() does not either). From scene 2 on "stock"
kept the last config's max_age (exp_10: the defence; exp_09: 3), and exp_09 point_support_r2 ran at max_age=3 throughout. exp_09 also
re-drew the decoy between the stock search and the replays. AFFECTED, do not cite: exp_09 (all runs, 30.6/20.5/27.8/27.6%), exp_10
(Oct 2.31/3.31 15/16, and the 2026-12-01 partial). NOT affected: AMOTA 0.6084/0.6127 (config), exp_48/14/35/36/37 (no max_age override).
Fixed (explicit 7, per-placement seeding); run_ma3_fixed.sh runs exp_10 -> exp_49 -> exp_09.

### 2026-12-01 — exp_10 and exp_49 finished, 8.2 fusion rule updated
exp_10 max_age=3 (20261201_092056, 28 victims), frames/victims: stock 76/28, non-adaptive 56/19, adaptive 70/24; GT 14/9, 5/5, 12/7.
exp_49 (20261201_112616, 150 scenes, seeds 1..3, tau_CP 0.3), missed trials JDT3D/OR/AND: two-wheeler 25.3/20.9/61.4 (GT 13.2/8.2/43.4),
car 6.5/3.2/12.3, pedestrian 5.2/0.7/10.0. Phantom car (decoy at car) 5.5/26.7/5.5. AND misses include clean CenterPoint misses.
defense.tex 8.2: rule now OR on two-wheelers, JDT3D unchanged elsewhere; new tab:fusion; fig_defense_arch redrawn and caption changed.
Table row label in tab:system "OR, two-wheelers". 8.1/8.3/8.4 numbers still pending exp_09.

### 2026-12-01 — Section 8 and evaluation text refresh (all items not waiting on exp_09)
8.1: adaptive claim and AMOTA from exp_10/AMOTA max_age=3; heading "Internal fixes are partial". 30.6/20.5/27.8/27.6% left in place with a
% PENDING exp_09 comment. 8.4, tab:system caption, introduction, conclusion reworded to "recovers most of the erasure".
8.3: floor 0.087 -> 0.090, entering 0.25 -> 0.17 (n=12), voxels 194 vs 60, points 66 vs 60. Persistence 0.13 -> 0.25: exp_26 placed decoys on a
stand-in +x axis, exp_29 c=0 used the recorded placements. 0.98 appearance is still exp_26, stand-in stated in text. plot_14 floor now read from exp_27.
evaluation.tex: 17% -> 23.2% (decoy held-out, two places), 12% lower bound -> 17% estimate; discussion/background "lower bound" -> estimate.
Abstract NOT changed (user instruction), still says coast-capping "is defeated once the attacker adapts".

### 2026-12-01 — abstract coast-cap clause
"is defeated once the attacker adapts" -> "still erases 24 of the 28 tracks erased without a defense" (exp_10 20261201_092056), user approved.

### 2026-12-01 — abstract shortened
Long version kept as claude-output/abstract_long_<ts>.tex. All numbers kept.

### 2026-12-01 — timing attack plan written
claude-output/design_notes/timing_attack_plan.md: on-demand erasure over the braking window. STEP 0 = feasibility count
(erasable AND in-conflict GT two-wheelers) decides scenario-study vs population. Gated behind exp_09 + 8.1 close. Nothing launched.

### 2026-12-01 — exp_50 timing feasibility (STEP 0) = ZERO
exp_50_timing_feasibility.py (CPU, ran alongside exp_09). Full-val erased pool (victims_20261120_124924.csv): 28 erased, 12 GT-matched
(range-nearest 2m; paper's 2D-position match gives 9). n_conflict = 0: NO erased real two-wheeler is closing + close (<=5m in blackout)
+ bounded TTC (<=6s). Robust: near=10m/ttc=12s still 0. Closest sep during blackout 13.5m; closest min_sep over 8s horizon 9.7m.
Confirms discussion.tex structurally: erasable victims (distant/weak) do not overlap in-conflict victims (close). DECISION: timing
experiment = controlled scenario study on exp_46 geometry, NOT a population collision probability. results/tables/exp50_timing_feasibility/*_20261201_162940.

## 2026-12-03  Paper 1 conference presentation (Beamer)
Built a clean talk deck for Paper 1 at claude-output/presentation/{slides.tex,slides.pdf,build.sh}.
24 pages, 16:9, custom minimal theme (dark-slate bars + crimson accent, matches the paper's
red/grey figures), pdflatex-only (metropolis was unusable here: lualatex cannot build its OTF
font cache in the sandbox). Reuses the existing paper figures via \graphicspath to
../paper1_overleaf/figures/. Flow: problem in JDT3D -> attack/proposal/method -> results (each
results figure carries a "What this figure answers" question box per the user's request) ->
defense -> takeaways. All numbers taken from the current paper sections (validated figures only;
avoided the exp_09-pending 30.6/20.5/27.8/27.6% coast-cap percentages, used the 19/24-of-28 framing).
Author/institute left as [Your name]/[Your lab] placeholders for the presenter to fill.

## 2026-12-03  Paper 1 presentation -- revision 2 (per user feedback)
Reworked claude-output/presentation/slides.{tex,pdf} (now 27 pages). Changes: (1) more formal
scientific tone, neutral block labels (Thesis / Research question / Exploited property / Claim);
(2) figure slides now state the question directly in bold instead of a "What this figure answers"
box, with a short topic frame title; (3) added a Threat model slide (goal / capability / knowledge /
out-of-scope, from paper Background); (4) reworked Conclusions (5 crisp points); (5) font changed to
TeX Gyre Heros (Helvetica-grade), and title + last two slides moved to light backgrounds (dropped the
dark canvases the user disliked); (6) added the paper's Figure 2 (fig_overview) as an "Attack overview"
slide. Still pdflatex-only, figures reused via \graphicspath.

## 2026-12-03  Phase 1 (reviewer response): abstract reframed around real-object numbers
Both simulated USENIX reviews flagged the abstract/title as overclaiming (leading with 33.7% / 3 s
when the safety-relevant confirmed-real-object numbers are 17.0% / 1.5 s). Reframed sections/abstract.tex
to lead with confirmed real two-wheelers: 17.0% (9/53) oracle, 11.6% held-out, median 0.5 s / max 1.5 s.
Demoted 33.7% (23.2% held-out) and the ~3 s tail to an explicitly-labeled upper bound whose longest
erasures fall on unmatched tracker hypotheses, not confirmed road users. Softened the collision
sentence to a duration-parameterized consequence demonstration (not a measured real-object outcome),
noting the blackout exceeds any erasure observed on a confirmed road user. Ran through humanizer;
no dashes, no semicolons. Compiles (main.pdf, 19 pp). Backup at claude-output/abstract_backup_20261203_221245.tex.
Abstract now ~310 words (was 286); trimming deferred to the final 13-page cut per user. Title needs no
change (it never contained the 3 s / 33.7% claims). NEXT Phase-1 items: verify the persistence figure
(bars sum to 21 vs caption's 28), reconcile appendix 35/41 vs 9 real, add the 6019 vs 5852 footnote,
add CIs, then reframe the safety-section prose.

## 2026-12-03  Phase 1 (cont.): safety-section reframe + persistence figure fix
(1) SAFETY (sec:safety) reframed per both reviews. Renamed to "Safety Consequence: A Duration-Sensitivity
Analysis". Restructured so the honest boundary LEADS: opening now states we report safe outcomes alongside
unsafe, and that replaying the ACTUAL measured real-object erasures (0.5-1.5 s, never in-path on logged
paths, Fig safetydist) leaves the planner safe. The scene-1064 collision is framed up front as a
duration-parameterized consequence demonstration (blackout ~3 s exceeds this object's own 0.5 s erasure),
not a realized real-object outcome. Added closing note that persistent failure to report a real road user
on clean input is a meaningful perception-integrity vulnerability even without a realized collision. All
numbers preserved; humanizer pass; no dashes/semicolons in new prose. Backup: claude-output/safety_backup_*.tex.
(2) PERSISTENCE FIGURE (reviewer "Critical"): fig_persistence was stale, generated from an OLD audit run
(20261020_015306: 75 victims, 21 erased; bars summed to 21 vs caption's 28). Root cause: plot_09_persistence.py
default --run pointed at the old run. Fixed default to the canonical 83-victim/28-erased audit
(exp23_oracle_audit/victims_20261125_022215.csv), regenerated. New dist {1:11,2:6,3:3,4:1,5:2,6:5}=28,
median 2 (~1 s), max 6 (~3 s), matching the caption and the 33.7% rate. Copied to overleaf figures, paper
recompiles (19 pp). Deck recompiled too (shares the figure). Old fig backed up in claude-output.

## 2026-12-03  Phase 1 (cont.): remaining flagged inconsistencies + CIs + black-box relabel
(a) APPENDIX reconciliation (appendix_probe.tex): the "35 of 41 recoveries are real objects" wording
collided with S4.2's 9 ground-truth-matched. Clarified: the 25 probed victims are a within-model
diagnostic subset of the 28 erased tracks, NOT the nine GT-matched objects; the 35 are frames on victims
with a clean-tracked baseline (vs the 6 from the scene-1064 phantom). Different eligibility than the
17.0% real-object rate, now stated explicitly.
(b) FRAME-COUNT footnote (defense.tex): explained 6,019 vs 5,852. Verified in exp_14_fused_defense.py
line 101 (keys require i>=10), so 5,852 = key frames with a full 10-sweep buffer (per-scene warmup
excluded); 6,019 = full-val keyframes used for AMOTA (sec:bg).
(c) BLACK-BOX relabel: reframed the threat-model/attack framing from "black-box" to "query access"
(background.tex + attack.tex x2). Now: reads only reported output over candidate placements in
simulation, black-box in the no-gradient sense but queries repeatedly, so the deployable variant is the
fixed single placement. Left "black-box" where it is a correct taxonomy contrast (related.tex vs FADE
white-box) or an honest caveat (evaluation.tex range heuristic).
(d) CONFIDENCE INTERVALS: added Clopper-Pearson 95% CIs. New "Oracle 95% CI" column in Table 1
(<=0.5: 40-100; 0.5-0.7: 48-82; 0.7-0.9: 1-29; >0.9: 0-14; All: 24-45) + caption note. Headline CIs in
text: 28/83 = 33.7% [23.7, 44.9]; 66.7% [48.2, 82.0]; 9/53 = 17.0% [8.1, 29.8].
All humanized, no dashes/semicolons in new prose. Paper compiles (19 pp). Phase 1 writing items now done
except the final 13-page cut (deferred to last by user). Not yet started: Phase 2 (fresh-route/drift
intervention) and Phase 3 (second LiDAR TBP tracker).

## 2026-12-03  Phase 2 DONE: fresh-route intervention (mechanism causality)
The deferred "targeted intervention that selectively strengthens the fresh proposal route" (discussion.tex
future work; both USENIX reviews wanted the mechanism made causal). Scripts: exp_25_postdecoder_probe.py
run across all 25 erased-victim scenes (Part A), exp_51_freshroute_intervention.py (Part A analysis +
Part B clean-val FP pass). Design note: claude-output/design_notes/phase2_freshroute_intervention.md.

RESULT (decisive). Part A: on the 71 erased victim-frames (25 victims) the newborn/fresh query at the
victim has median 0.138, max 0.396 -- it NEVER reaches tau=0.40, while the carried query sits at median
0.373 (just under). Recovery via the fresh route alone needs a drastic fresh-only threshold tau_f.
Part B (clean full val, 150 scenes, 5852 key frames = the S8.1 denominator): the FP cost of that tau_f.
Combined (combined_20261203.csv):
  tau_f  frame-recovery  victims(any)  added newborn 2w/frame  phantom%
  0.40   0/71 (0%)       0/25          0.0                     --
  0.25   8/71 (11%)      6/25          2.7                     97.9
  0.20   15/71 (21%)     9/25          6.3                     98.5
  0.16   25/71 (35%)     13/25         12.7                    98.9
  0.12   48/71 (68%)     18/25         27.7                    99.2
Baseline clean JDT3D two-wheeler FP = 1.2/frame. So recovering even ~35% of erased frames via the fresh
route costs 12.7 added phantom two-wheelers/frame (98.9% false), ~10x the clean FP rate; ~68% needs 27.7
(99.2% false). This causally confirms the temporal-dependence mechanism (S7) and completes the "no
internal single-model fix works, redundancy needed" story for the FRESH route, the complement of the
carried-route consistency-restore (1.57 phantom 2w/frame, 98%, S8.1). CPU analysis safe; GPU passes run
one-at-a-time. NEXT: integrate into S7/S8 + move it out of discussion.tex future-work (pending user OK).

## 2026-12-04 Phase 2 written into the paper (reviewer response)

DONE. Integrated the fresh-route intervention result (exp_25 + exp_51, run 2026-12-03) into
paper1_overleaf as prose + one table. Three edits, all humanized, no dashes/semicolons:
- sections/defense.tex (S8.1): new paragraph "Forcing the fresh route confirms the mechanism
  causally" + Table tab:freshroute (tau_f sweep: recovery of 71 erased frames / 25 victims vs added
  newborn two-wheelers/frame and unmatched% on clean full val). Max newborn score 0.396, never clears
  tau=0.40; 35% recovery costs 12.7 FP/frame (98.9% unmatched), 68% costs 27.7 (99.2%); vs clean 1.2/fr
  and carried-route consistency gate 1.57/fr. Conclusion: neither route supports an internal fix.
- sections/residual.tex (S7): one causal forward-reference sentence (measurement -> intervention,
  rules the fresh route out as an internal fix).
- sections/discussion.tex (S9): removed the fresh-route intervention from the future-work list;
  now stated as done, pointing to S8.1.
Compiles clean, 20 pp (was 19), all refs resolved. Memory + design note already hold the numbers.

## 2026-12-05/06 exp_48 detect->reset->replay vs real 3D-TC2 (Option B)

DONE. New script scripts/exp_48_detect_reset_replay.py. Runs the S7 "does detection help?" test with
the REAL 3D-TC2 (MotionNet + CMCS): 3D-TC2 detects the spoof, resets the JDT3D tracker when it fires,
then the identical clean follow frames are replayed. Three arms per victim: noDef (A, keep attacked
state), detReset (D, reset at the frame 3D-TC2 fires), oracleReset (C, reset at the clean-follow
boundary = paper Table-4 reset arm = perfect-detector ceiling). Two modes: --mode recorded reuses the
28 canonical erased victims + placements from exp06 victims_20261120_124924.csv; --mode search re-finds
victims+placement per scene. CMCS trigger is lenient (360 deg, any inconsistency) to steelman the
defense; the in-gate (front-near X[-8,8] Y[8,30]) flag is recorded separately.

Both runs serialized on the GB10 overnight. RESULT: reset does NOT prevent the residual, it BACKFIRES,
and the two modes agree:
  metric                recorded(n=28)   search(n=23)
  det coverage              100.0%          95.7%
  in-gate                     3.6%           0.0%
  mean erased A/D/C       1.86/2.89/2.82  2.00/2.91/2.91
  erased-only A/D/C       2.48/3.05/3.00  2.30/3.05/3.05
  recovered by detReset      4/21            3/20
  made worse by reset        12/28           8/23
  reset NEWLY erased A=0->D>0  5              1
Mechanism: resetting deletes the weak carried query the victim survives on (fresh score ~0.16 < tau=0.40)
and wipes ALL tracks, so mean blackout rises and reset newly erases VRUs the attack never touched. The
one in-gate victim (scene-1072 motorcycle @25m): realistic detReset did NOT recover (A1 D1), only oracle
did (C0) - gap is pure detection timing (fired 1 frame early, last dirty frame re-corrupts).
Outputs: results/tables/exp48_detect_reset_replay/{victims,summary}_20261205_231903 (recorded),
_233010 (search). Smoke _224326 (n=3).

Adapted-3D-TC2 steelman (widen gate to 360deg, NOT architecture; honest scope <=32m due to MotionNet's
+-32m grid): <=32m erased subset n=15 -> recovery still only 2-3/15, mean 2.73->2.87/2.80. Coverage is
NOT the bottleneck; the reset itself is. Cost: widening the gate = ~39% benign FP (exp_47) = resets on
~4/10 clean frames = breaks tracking, so adapted-3D-TC2 is a steelman not deployable.
NEXT (pending user OK on wake): write S7 para "faithful 3D-TC2 -> adapted 3D-TC2 -> both fail, different
reasons (coverage vs the reset)"; user to pick recorded vs search for the headline (recorded = canonical).

## 2026-12-06 exp_48 result written into the paper (S7 temporal detection)

DONE. Folded the detect-then-reset-then-replay result into paper1_overleaf as prose, no new table
(tab:causal in architecture.tex already carries the oracle reset arm: attacked 23/23 mean 2.52,
clean-swap 0/23, reset 17/23 mean 2.87). Two edits to sections/defense.tex, humanized, no dashes/semicolons:
- Removed the hedge "we have not run the full detect-then-reset-then-replay pipeline" (now "we take up
  ... below").
- New \paragraph after fig:coherence in sec:temporal: the strongest reset (at the clean-follow boundary)
  is tab:causal's reset arm and already fails (17/23). A realizable 3D-TC2 (released MotionNet + cell-match
  counting, front-near gate widened to 360deg; published gate covers only 1/28) flags every attacked
  victim, yet reset raises mean blackout 1.86->2.89 and recovers only 4/21, fires one frame early so the
  last dirty frame re-suppresses, and drops ALL tracks so it newly erases 5 untouched road users. <=32m
  honest scope: 2/15. No reset timing beats the oracle, which already leaves most erased.
User decisions honored: headline = recorded (n=28); go-ahead given for the paragraph. Compiles clean,
20 pp, tab:causal + 3dtc2 refs resolve. Search run (n=23) kept as the robustness confirmation in memory,
not printed. Still pending (separate): defense.tex:11 invalid coast/prune numbers, 13pp cut, SCATR.

## 2026-12-06 (addendum) added tab:reset to the paper
User wanted the 3D-TC2/adapted result as a table, not only prose. Added tab:reset to defense.tex after
fig:coherence: 4 rows (None baseline / 3D-TC2 published gate 1/28 / 3D-TC2 adapted 360deg 28/28 / Oracle),
cols Flagged, Recovered (of 21), Mean erased frames (over 28), Added erasures. Faithful gate 1/28 rec 0/21
mean 1.86 added 0; adapted rec 4/21 mean 2.89 added 5; oracle rec 5/21 mean 2.82. <=32m scope (2/15) in
the caption. Paragraph now cites Table~\ref{tab:reset}. Compiles clean, still 20 pp, refs resolve.

## 2026-12-06 defense.tex §8.1 coast/prune numbers corrected (bug-fixed exp_09)
Closed the long-standing defense.tex:11 PENDING. Replaced the buggy exp_09 20261125 percentages with the
bug-fixed exp_09 20261201_142334 values: coast-cap -32.1% victims (28->19) / -26.3% frames (0.905->0.667);
support-prune -14.3% victims (28->24) / -15.8% frames (0.905->0.762), averaged/totaled over the 84-victim
matched-replay pool (28 erased w/o defense, 76 total erased frames). Reworded support-prune "comparable to
coast-capping" -> "about half the reduction coast-capping gives" (now clearly weaker, which reinforces the
"internal fixes are partial" thesis). Deleted the % PENDING comment. Root cause (logged 2026-12-01):
max_age leaked between exp_09 configs so point_support secretly ran at max_age=3, plus the decoy was
re-drawn between baseline and replay -- same nuScenes data, a code bug, not different data. The exp_10
adaptive numbers (76/28, 56/19, 70/24; GT 14/5/12) and AMOTA 0.613/0.623 were ALREADY the fixed values
(re-run Dec 1), so only the 4 percentages + 1 phrase + the comment changed. Compiles clean, 20 pp.
§8.1 now fully self-consistent.

## 2026-12-06 abstract + contributions surface the detect-reset result (commit 49b2f61, pushed)
Added one sentence to abstract.tex ("Resetting the tracker when a temporal detector flags the spoof does not
pre-empt the residual.") and one to the contributions defense bullet in introduction.tex (full
detect-then-reset-then-replay with 3D-TC2; the reset discards the carried query the weak victim depends on).
Source: exp_48 recorded run 20261205_231903, tab:reset in defense.tex. The same commit also carries the
earlier uncommitted full-val refresh edits in these two files (33.7%/23.2% sampled tracks, 66.7% band,
17.0% = 9/53 confirmed two-wheelers, <=1.5 s confirmed, semicolons removed). Compiles clean, 20 pp.
Pushed to GitHub main (9cb169b..49b2f61). Other full-val refresh files in paper1_overleaf remain uncommitted.

## 2026-12-06 course-submission bundle assembled (AfterTheAttackEnds-submission/)
Packaged the single-brief-spoof (single-frame attack) version for a project-course submission: paper + code.
Location: Usinex/AfterTheAttackEnds-submission/ (a standalone local git repo on branch main, ONE commit, NO
remote, NOT pushed -- user will publish it under an organization). Layout: paper/ (paper1_overleaf source +
compiled main.pdf, 20 pp, rebuilds self-contained via build.sh), code/ (full reclat package + 56 curated
scripts + this log + requirements.txt), results/tables/ (data behind the paper's numbers for the used exps).
Curation = "only what the paper uses": 6 checks, 32 exp_, 11 stats_, 6 plot_/viz_, gt_support. EXCLUDED and
listed in the bundle README: temporal-campaign exp_39-46/exp_50/plot_15-19, generality exp_21, superseded
exp_01/02/26, unreported audits exp_23/35/36 + exp_37_gate_clean_cost, camera exp_15/17. 434 files, 30M.
Nothing in claude-output was modified; nothing was pushed to GitHub.
