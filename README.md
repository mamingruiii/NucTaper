# NucTaper

Scale-aware contour refinement for lightweight nuclear instance segmentation and classification with limited labels.

[中文说明](README.zh-CN.md) · [File guide](docs/files.zh-CN.md) · [Sources](docs/provenance.md) · [Fold results](results/accuracy.csv)

NucTaper processes 256 × 256 RGB histology tiles. A shared decoder predicts foreground and horizontal and vertical distance maps. Watershed generates candidate nuclei. The type head combines 384 token features with 108 local color features. A separate quality head ranks the candidates and estimates how many to keep.

Scale-aware contour refinement (SCR) samples 24 rays per candidate. A 721-parameter regressor predicts radial displacements. An outward offset decreases linearly to zero at the lower quartile of predicted areas on labeled training tiles. Both the ranking and the type predictions use the original masks. Turning SCR on preserves the selected IDs and types.

## PanNuke results

Three rotations, approximately 5% dense labels, seed 42. Scores are fold means. Counts are totals over 7,901 test tiles from the archived experiments.

| Mode | bPQ | mPQ | Matches | False positives |
| --- | ---: | ---: | ---: | ---: |
| system | 0.47160 | 0.26964 | 118,315 | 62,369 |
| system_scr (default) | 0.47782 | 0.27355 | 118,997 | 61,687 |

## Install

Use Python 3.10 or 3.11 and [PyTorch](https://pytorch.org/get-started/locally/). Training requires a CUDA device with BF16 support. Prediction and tests can run on CPU.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python -m nuctaper --help
~~~

On Windows use PowerShell and activate with `.\.venv\Scripts\Activate.ps1`. Install the appropriate PyTorch build before the editable install.

## Data and training

Obtain [PanNuke](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/) and the ViT-S/16 [HIPT](https://github.com/mahmoodlab/HIPT) encoder separately. Keep the original image order. Place the arrays for each fold in raw/fold1, raw/fold2 and raw/fold3. Images are RGB in the range 0 to 255. Masks contain five instance channels and an optional background channel. The converter writes one file per tile and refuses to overwrite existing files.

~~~bash
for i in 1 2 3; do
  python -m nuctaper prepare --fold $i --images raw/fold$i/images.npy --masks raw/fold$i/masks.npy --data data
done
~~~

Run from the repository root. These Bash commands train the teacher and student, fit the readouts and SCR, then evaluate each held-out fold.

~~~bash
set -e
for i in 1 2 3; do
  cfg=configs/fold$i.json
  dir=runs/fold$i
  python -m nuctaper train --config "$cfg" --data data --dino weights/vit256_small_dino.pth --epochs 100 --out "$dir"
  python -m nuctaper fit --config "$cfg" --data data --geometry "$dir/shared_ssl.pth" --epochs 100 --out "$dir/heads.pth"
  for mode in system system_scr; do
    python -m nuctaper evaluate --config "$cfg" --data data --geometry "$dir/shared_ssl.pth" --heads "$dir/heads.pth" --mode "$mode" --out "$dir/$mode.json"
  done
done
python scripts/aggregate.py runs/fold{1,2,3}/system_scr.json
~~~

## Label budget experiments

The paper used 100 epochs per stage. Pass the same `--budget` to train, fit and evaluate. The options are 5, 10, 25, 50 and 100. Without this option the original config is used. Each budget uses a prefix of the same seeded permutation. Use a separate run directory for each fold, budget and protocol.

**Paper protocol** (`--protocol paper`, default). Below 100%, a student step normally uses two labeled tiles and two unlabeled tiles. At 100% the student uses two labeled tiles per step with BF16 autocast and skips the teacher and cache. The student takes about twice as many updates as at 50%. The training objective and the batch seen by BatchNorm also change. These results measure the response of the training recipe to different budgets.

**Paired control** (`--protocol paired`). The 50% subset A and complement B are shuffled independently. Both budgets see the same batches, typically 2A + 2B, including the same shorter batch at the end. At 50% only A has dense targets. At 100% both halves have dense targets. The foreground core loss can be enabled on B in both arms. The launcher reuses the exact masks from the teacher trained on A, checking the fold, labeled IDs, encoder, epochs and dataset path. The alternative control omits this loss from both arms. No teacher is trained in the latter case.

~~~bash
python scripts/paired_budget.py --data data --dino weights/vit256_small_dino.pth --out runs/budgets --core on
python scripts/paired_budget.py --data data --dino weights/vit256_small_dino.pth --out runs/budgets --core off
~~~

Add `--dry-run` to inspect the commands. Each invocation covers three rotations and both budgets. Results are saved in `core_on` or `core_off` with separate fold, budget and SCR settings. The paired runs are new controls. The archived paper results use the original protocol.

## Prediction and timing

~~~bash
python -m nuctaper predict --image tile.png --geometry runs/fold1/shared_ssl.pth --heads runs/fold1/heads.pth --out outputs/tile.npz
python scripts/benchmark.py --config configs/fold1.json --data data --geometry runs/fold1/shared_ssl.pth --heads runs/fold1/heads.pth --batch 1 --device cuda
~~~

The NPZ contains inst (instance IDs) and type_map (type per pixel). Zero denotes background. Count unique positive IDs because the output can contain gaps. Classes 1 through 5 are neoplastic, inflammatory, connective, dead and epithelial.

[Checkpoint format and archived weights](docs/checkpoints.md). This release covers the five-class PanNuke pipeline. External comparison models and private research artifacts are excluded.
