# EnhanceCenter — paper reproduction package (MOT17 half-val)

Code to reproduce the MOT17 half-val result of
*EnhanceCenter: Elevating Point-Based Tracking with Rich Feature Representation* (Table 5).
Datasets are not included.

**Model weights are not included in this repository** (each file exceeds GitHub's 100 MB limit).
Place `mot17_half_ablation_fairmot34.pth` and `vit_model_weights_17_full.pth` in `models/`
before running.

## Expected result

| | IDF1 | MOTA | FP | FN | IDs | MT | ML |
|---|---|---|---|---|---|---|---|
| Paper (saved run, 2024-08-03) | 74.4 | 73.9 | 3,446 | 10,077 | 543 | 176 | 41 |
| This package (2026-12-03 re-run) | 74.4 | 73.9 | 3,452 | 10,074 | 546 | 176 | 41 |

The leftover gap (FP +6, IDs +3) comes from the CUDA build: the paper run used
torch 1.12.1+cu113, the re-run +cu116, and detector boxes differ by ~0.01 px.
`reference_results/mot17_halfval_paper/` holds the original 2024-08-03 output files
and options, for row-by-row comparison.

## Layout

```
run_paper.sh            one-command evaluation
src/                    CenterTrack (DLA-34 + DCNv2) + similarity module + tracker
  lib/model/Similarity_attn_per.py   ResNet18 ROI features, channel -> temporal -> spatial attention
  lib/utils/tracker.py               Kalman + two-stage association (embedding used as a gate)
  lib/detector.py                    loads models/vit_model_weights_17_full.pth
models/
  mot17_half_ablation_fairmot34.pth  detector (trained on MOT17 train-half)
  vit_model_weights_17_full.pth      similarity module weights
reference_results/      paper's saved tracking output (7 FRCNN sequences) + opt.txt
data/                   put MOT17 here (not included)
```

## Setup

1. Python 3.9, PyTorch 1.12.1 with CUDA 11.x, then `pip install -r requirements.txt`.
2. Build DCNv2 against the same CUDA 11.x toolkit that torch was built with:
   ```
   cd src/lib/model/networks/DCNv2 && python setup.py build_ext --inplace
   ```
3. Prepare MOT17 (standard CenterTrack recipe):
   ```
   data/mot17/train/MOT17-02-FRCNN/...   (unzipped MOT17 train/test)
   cd src/tools && python convert_mot_to_coco.py
   ```
   This writes `data/mot17/annotations/val_half.json` (FRCNN sequences, second half of each video)
   and `gt/gt_val_half.txt` per sequence, which the evaluation uses.
4. On first run torchvision downloads the ImageNet ResNet18 (`resnet18-f37072fd.pth`, then
   overwritten by `models/vit_model_weights_17_full.pth`), so internet access or a warm
   `~/.cache/torch` is needed.

## Run

```
./run_paper.sh [exp_id]
```

Results go to `exp/tracking/<exp_id>/results_mot17halfval/`; motmetrics prints the table at the end.
2,652 frames; about 0.6–0.8 s per frame was measured on a shared, heavily loaded RTX 3090
workstation (per-ROI ResNet18 features dominate). If `val_half.json` contains all
three detector copies (DPM/FRCNN/SDP, 21 sequences), counts such as FP/FN/IDs triple while
IDF1/MOTA stay the same.

## Settings that matter

- `--max_age 15` (the August 2024 default; later code defaulted to 30 → IDF1 73.7).
- ResNet18 similarity module with `vit_model_weights_17_full.pth`. A later MobileNetV2 variant
  (`mobilenetv2_17_half.pth`) gives IDF1 70.0 and is not the paper configuration.
- Detection thresholds: `--track_thresh 0.4 --pre_thresh 0.5`, `--pre_hm --ltrb_amodal --cur_hm`.
