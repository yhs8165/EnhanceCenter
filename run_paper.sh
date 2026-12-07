#!/bin/bash
# EnhanceCenter: reproduce paper Table 5 (MOT17 half-val) row.
# Usage: ./run_paper.sh [exp_id]     (run from anywhere)
# Needs: data/mot17 prepared (see README), DCNv2 built in src/lib/model/networks/DCNv2.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT/src"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
export PYTHONPATH="$ROOT/src/lib/model/networks/DCNv2${PYTHONPATH:+:$PYTHONPATH}"
python -u test.py tracking --exp_id "${1:-paper_repro}" --dataset mot --dataset_version 17halfval \
  --pre_hm --ltrb_amodal --track_thresh 0.4 --pre_thresh 0.5 \
  --load_model ../models/mot17_half_ablation_fairmot34.pth --cur_hm --test --max_age 15
# results: exp/tracking/<exp_id>/results_mot17halfval/ ; metrics are printed at the end of the log.
