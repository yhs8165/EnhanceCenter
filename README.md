# EnhanceCenter

#### EnhanceCenter is a center-point-based multi-object tracker that adds appearance features and a two-stage association to CenterTrack while keeping its lightweight DLA-34 detector.

<p align="center"><img src="assets/framework.png" width="800"/></p>

> [**EnhanceCenter for improving point based tracking and rich feature representation**](https://doi.org/10.1038/s41598-025-88924-2)
>
> Hyun-Sung Yang, Sung-Wook Park, Se-Hoon Jung, Chun-Bo Sim
>
> *[Scientific Reports 15, 5214 (2025)](https://doi.org/10.1038/s41598-025-88924-2)*

## Abstract
In this study, we propose EnhanceCenter, a multiple-object tracking model that demonstrates enhanced tracking efficiency and stability while reducing dependencies on computationally intensive detectors. EnhanceCenter, based on the CenterTrack method, introduces three key improvements. First, a channel–spatial–spatial feature fusion module effectively utilizes object appearance information, enhancing tracking in complex scenes. Second, the backbone network weights are optimized for multiple-object tracking tasks, enabling more effective feature extraction. Lastly, an improved association method increases long-term tracking stability, maintaining consistency during occlusions or detection failures. Experiments on various MOT benchmarks demonstrated the performance of EnhanceCenter against models using high-performance detectors. On the MOT17 test set, EnhanceCenter outperformed CenterTrack with a 1.6% improvement in IDF1 and achieved a HOTA of 55.1%, surpassing leading center-point-based tracking studies, such as TransTrack and TransCenter. The MOT20 dataset showed a significant 13% improvement in IDF1 compared to CenterTrack. This research underscores the potential of lightweight detectors in achieving state-of-the-art multiple-object tracking performance, paving the way for more efficient tracking solutions in complex environments.

## Tracking performance
### Results on MOT challenge test set
| Dataset | MOTA | IDF1 | HOTA | MT | ML | FP | FN | IDs |
|---------|------|------|------|----|----|----|----|-----|
|MOT16    | 67.5 | 63.7 | 52.5 | – | – | 4705 | 53407 | – |
|MOT17    | 70.4 | 66.3 | 55.1 | 38.9% | 21.0% | 29811 | 132702 | – |
|MOT20    | – | – | – | – | – | 26842 | 244403 | 2339 |

Values are those reported in the paper (Tables 2–4); "–" means not reported.

### Visualization results on MOT17 half val
Top: CenterTrack, bottom: EnhanceCenter, on MOT17-10 (left) and MOT17-11 (right).

<p align="center"><img src="assets/qualitative.png" width="800"/></p>

## Installation
Step1. Install EnhanceCenter.
```shell
git clone https://github.com/yhs8165/EnhanceCenter.git
cd EnhanceCenter
pip3 install -r requirements.txt
```
Tested with Python 3.9.7, PyTorch 1.12.1 and CUDA 11.x on Ubuntu with an RTX 3090.

Step2. Build [DCNv2](https://github.com/jinfagang/DCNv2_latest) with the same CUDA 11.x toolkit that PyTorch was built with.
```shell
cd src/lib/model/networks/DCNv2
python3 setup.py build_ext --inplace
```

## Data preparation
Download [MOT17](https://motchallenge.net/) and put it under `<EnhanceCenter_HOME>/data` in the following structure:
```
data
   └——————mot17
            └——————train
            └——————test
```
Then convert the annotations:
```shell
cd src/tools
python3 convert_mot_to_coco.py
```
This writes `data/mot17/annotations/{train_half,val_half,train,test}.json` and `gt/gt_val_half.txt` for each sequence.
`src/tools/get_mot_17.sh` does the download and conversion in one step.

## Model zoo
Put the weights under `<EnhanceCenter_HOME>/models`. The weights are not included in this repository.

| Model | Description |
|-------|-------------|
| mot17_half_ablation_fairmot34.pth | Detector (DLA-34), trained on MOT17 half train |
| vit_model_weights_17_full.pth | CSS appearance module (ResNet-18) |

On first run torchvision downloads the ImageNet ResNet-18 weights, which are then overwritten by `vit_model_weights_17_full.pth`, so internet access or a warm `~/.cache/torch` is needed.

## Tracking
* **Evaluation on MOT17 half val**

```shell
cd <EnhanceCenter_HOME>
./run_paper.sh [exp_id]
```
which runs
```shell
cd src
python3 test.py tracking --exp_id mot17_half --dataset mot --dataset_version 17halfval \
  --pre_hm --ltrb_amodal --track_thresh 0.4 --pre_thresh 0.5 \
  --load_model ../models/mot17_half_ablation_fairmot34.pth --cur_hm --test --max_age 15
```
Results are written to `exp/tracking/<exp_id>/results_mot17halfval/`, and motmetrics prints the summary at the end.
You can get 74.4 IDF1 and 73.9 MOTA with the weights above.

`reference_results/mot17_halfval_paper/` holds the tracking output of the paper run (7 FRCNN sequences) and its options file for per-sequence comparison.
A different CUDA build can shift the counts slightly (FP +6, IDs +3 with torch 1.12.1+cu116 instead of +cu113).

## Citation

```
@article{yang2025enhancecenter,
  title={EnhanceCenter for improving point based tracking and rich feature representation},
  author={Yang, Hyun-Sung and Park, Sung-Wook and Jung, Se-Hoon and Sim, Chun-Bo},
  journal={Scientific Reports},
  volume={15},
  pages={5214},
  year={2025},
  doi={10.1038/s41598-025-88924-2}
}
```

## Acknowledgement

A large part of the code is borrowed from [CenterTrack](https://github.com/xingyizhou/CenterTrack), [DCNv2](https://github.com/jinfagang/DCNv2_latest), [FairMOT](https://github.com/ifzhang/FairMOT) and [DeepSORT](https://github.com/nwojke/deep_sort). Many thanks for their wonderful works.
