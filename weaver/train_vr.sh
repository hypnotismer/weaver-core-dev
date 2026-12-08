#!/bin/bash

config=./data_new/inclv10/vr_MD_inclv10beta4_parquet.yaml
PREFIX=VR_GloParT_v3beta4_full_parquet_MD
VR_DATA_DIR=/publicfs/cms/user/kouzx/dnntuples/VRslim-v1-parquet

# 375 classification + 2 unified regression + 375 class-conditioned regression.
modelopts="-o num_nodes 752 -o num_cls_nodes 375 \
-o use_swiglu_config True -o use_pair_norm_config True \
-o embed_dims [256,1024,256] -o pair_embed_dims [64,64,64] \
-o num_heads 16 -o num_layers 12 -o fc_params [(2048,0.1)] \
-o reg_kw {'gamma':5.,'composed_split_reg':[True,False],'as_resid_of':[0]} "

trainvalopts="--run-mode train,val --train-mode hybrid \
--batch-size 512 --start-lr 7e-4 --num-epochs 100 --optimizer ranger \
--num-workers 8 --fetch-step 1. --data-split-num 500 --data-split-num-val 100 "

# Run from weaver; edit run to dryrun/check and 0 to the desired GPU list.
source scripts/train_VR_GloParT_v3beta4.sh run 0 $modelopts $trainvalopts
