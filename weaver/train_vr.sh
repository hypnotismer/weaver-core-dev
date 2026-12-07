#!/bin/bash
# Full VR GloParT, using the selected Parquet cache produced from VRslim-v1.
#   bash train_vr.sh dryrun 0          # print the exact command
#   bash train_vr.sh check            # check all expected conversion outputs
#   bash train_vr.sh run 0            # single GPU
#   bash train_vr.sh run 0,1          # one process, shared loader, DataParallel
# Extra train.py options override defaults, e.g. --batch-size 256 --load-epoch 9.
set -euo pipefail
weaver_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$weaver_dir"
mode=${1:-run}
if (( $# )); then shift; fi
gpus=${1:-${VR_GPUS:-0}}
if (( $# )); then shift; fi

config=${VR_DATA_CONFIG:-./data_new/inclv10/vr_MD_inclv10beta4_parquet.yaml}
PREFIX=${VR_MODEL_PREFIX:-VR_GloParT_v3beta4_full_parquet_MD}

# Full architecture; radius is appended to the jet embedding before the head.
# 375 classification + 2 unified regression + 375 class-conditioned regression.
modelopts=(
    -o num_nodes 752 -o num_cls_nodes 375
    -o use_swiglu_config True -o use_pair_norm_config True
    -o embed_dims '[256,1024,256]' -o pair_embed_dims '[64,64,64]'
    -o num_heads 16 -o num_layers 12 -o fc_params '[(2048,0.1)]'
    -o reg_kw "{'gamma':5.,'composed_split_reg':[True,False],'as_resid_of':[0]}"
)
trainopts=(
    --batch-size "${VR_BATCH_SIZE:-512}" --start-lr "${VR_START_LR:-7e-4}"
    --num-epochs "${VR_NUM_EPOCHS:-100}" --optimizer ranger
    --num-workers "${VR_NUM_WORKERS:-8}" --fetch-step 1.
    --data-split-num "${VR_DATA_SPLIT_NUM:-500}"
    --data-split-num-val "${VR_DATA_SPLIT_NUM_VAL:-100}"
)
source scripts/train_VR_GloParT_v3beta4.sh "$mode" "$gpus" \
    "${modelopts[@]}" "${trainopts[@]}" "$@"
