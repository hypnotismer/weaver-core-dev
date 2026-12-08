#!/bin/bash
# Called by train_vr.sh; dryrun trains without TensorBoard or the training log file.
# Isolate exit, exec and shell options when this script is sourced.
(
set -euo pipefail
RUN=${1:?mode required}
GPUS=${2:-0}
if (( $# >= 2 )); then shift 2; else shift; fi
case "$RUN" in run|dryrun|check) ;; *) echo 'Use run, dryrun, or check.' >&2; exit 2;; esac
if [[ "$GPUS" != cpu && ! "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo 'GPU argument must be cpu, 0, or a list such as 0,1.' >&2; exit 2
fi
weaver_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$weaver_dir"
config=${config:-${VR_DATA_CONFIG:-./data_new/inclv10/vr_MD_inclv10beta4_parquet.yaml}}
PREFIX=${PREFIX:-${VR_MODEL_PREFIX:-VR_GloParT_v3beta4_full_parquet_MD}}
VR_DATA_DIR=${VR_DATA_DIR:-/publicfs/cms/user/kouzx/dnntuples/VRslim-v1-parquet}
manifest=${VR_MANIFEST:-$weaver_dir/data_new/inclv10/vr_parquet_manifest.json}
python_bin=${WEAVER_PYTHON:-/afs/ihep.ac.cn/users/k/kouzx/publicfs/miniconda3/envs/weaver/bin/python}
output_root=${WEAVER_DATA_ROOT:-$weaver_dir}
# Keep the fitted weight YAML/provenance in the project when redirecting training outputs.
prepared="$weaver_dir/model/$PREFIX/data_config.yaml"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export TENSORBOARD_DIR="$output_root/runs"

samples=(
    t_h2p:BulkGravitonToHHTo4QGluLTau_MX-600to6000_MH-15to250
    t_h2plowpt:BulkGravitonToHHTo4QGluLTau_MX-Var_MH-15to250_LowPt
    t_h2phm:BulkGravitonToHHTo4QGluLTau_MX-Var_MH-260to650
    t_hww:BulkGravitonToHHTo4W_MX-600to6000_MH-15to250_JHUVariableWMass
    t_hwxwx:BulkGravitonToHHTo4W_MX-600to6000_MH-15to250_JHUVariableWMass2DMesh
    t_hwwlowpt:BulkGravitonToHHTo4W_MX-Var_MH-15to250_LowPt_JHUVariableWMass
    t_hwxwxlowpt:BulkGravitonToHHTo4W_MX-Var_MH-15to250_LowPt_JHUVariableWMass2DMesh
    t_hwwhm:BulkGravitonToHHTo4W_MX-Var_MH-260to650_JHUVariableWMass
    t_hwxwxhm:BulkGravitonToHHTo4W_MX-Var_MH-260to650_JHUVariableWMass2DMesh
    t_hzz:BulkGravitonToHHTo4Z_MX-600to6000_MH-15to250_JHUVariableZMass
    t_hzxzx:BulkGravitonToHHTo4Z_MX-600to6000_MH-15to250_JHUVariableZMass2DMesh
    t_hzzlowpt:BulkGravitonToHHTo4Z_MX-Var_MH-15to250_LowPt_JHUVariableZMass
    t_hzxzxlowpt:BulkGravitonToHHTo4Z_MX-Var_MH-15to250_LowPt_JHUVariableZMass2DMesh
    t_hzzhm:BulkGravitonToHHTo4Z_MX-Var_MH-260to650_JHUVariableZMass
    t_hzxzxhm:BulkGravitonToHHTo4Z_MX-Var_MH-260to650_JHUVariableZMass2DMesh
    t_xggg:BulkGravitonToHHTo6Glu_MX-600to6000_MH-15to250
    t_xggglowpt:BulkGravitonToHHTo6Glu_MX-Var_MH-15to650_LowPt
    t_xggghm:BulkGravitonToHHTo6Glu_MX-Var_MH-260to650
    t_qcd:QCD_Pt_170toInf_ptBinned_TuneCP5_13TeV_pythia8
)
data=()
for sample in "${samples[@]}"; do
    data+=("${sample%%:*}:$VR_DATA_DIR/${sample#*:}/*.parquet")
done

# The two explicit lists both cover [0,1]. Split by physical-event hash below.
args=(
    scripts/train_vr_parquet.py --run-mode train,val --train-mode hybrid
    --network-config networks/example_ParticleTransformer2024PlusTagger_unified2_VR.py
    --data-config "$prepared" --file-fraction 1 --data-fraction 1 --seed 12345
    --extra-selection-train 'event_split<8000' --extra-selection-val 'event_split>=8000'
    --data-train "${data[@]}" --data-val "${data[@]}"
    --model-prefix "$output_root/model/$PREFIX/net"
    --predict-output "$output_root/predict/$PREFIX/pred.root"
)
# Match the baseline's fixed-size epochs, drawing from the full dataset pool.
# VR_FULL_EPOCH=1 removes both sample limits (train.py retains drop_last=True).
train_steps=false; val_steps=false
for arg in "$@"; do
    case "$arg" in
        --steps-per-epoch|--steps-per-epoch=*) train_steps=true;;
        --steps-per-epoch-val|--steps-per-epoch-val=*) val_steps=true;;
        --backend|--backend=*|--copy-inputs|--data-train|--data-train=*|--data-val|--data-val=*|--data-config|--data-config=*|--extra-selection-train|--extra-selection-train=*|--extra-selection-val|--extra-selection-val=*)
            echo "Set data/config through VR_* variables; this entry uses one shared loader and forbids $arg." >&2; exit 2;;
    esac
done
if [[ ${VR_FULL_EPOCH:-0} != 1 ]]; then
    if [[ $train_steps == false ]]; then args+=(--samples-per-epoch "${VR_SAMPLES_PER_EPOCH:-7680000}"); fi
    if [[ $val_steps == false ]]; then args+=(--samples-per-epoch-val "${VR_SAMPLES_PER_EPOCH_VAL:-1280000}"); fi
fi
if [[ $RUN == run ]]; then
    args+=(--log-file "$output_root/logs/$PREFIX/train.log")
    if [[ ${DISABLE_TENSORBOARD:-false} != true ]]; then args+=(--tensorboard "_$PREFIX"); fi
fi
if [[ $GPUS == cpu ]]; then args+=(--gpus ''); else args+=(--gpus "$GPUS" --use-amp); fi
args+=("$@")

prep=(--config "$config" --manifest "$manifest" --data-dir "$VR_DATA_DIR" --output "$prepared"
      --log-file "$output_root/logs/$PREFIX/prepare_weights.log")
if [[ ${VR_REMAKE_WEIGHTS:-0} == 1 ]]; then prep+=(--remake-weights); fi

if [[ "$RUN" == dryrun ]]; then
    printf 'Prepare/check: '; printf '%q ' "$python_bin" -u scripts/prepare_vr_training.py "${prep[@]}"; printf '\n'
    printf 'Train: '; printf '%q ' "$python_bin" "${args[@]}"; printf '\n'
fi
if [[ "$RUN" == check ]]; then
    exec "$python_bin" -u scripts/prepare_vr_training.py --config "$config" --manifest "$manifest" --data-dir "$VR_DATA_DIR" --check-only
fi
if [[ $GPUS != cpu ]]; then
    "$python_bin" - "$GPUS" <<'PY'
import sys, torch
ids = [int(x) for x in sys.argv[1].split(',')]
if not torch.cuda.is_available() or max(ids) >= torch.cuda.device_count():
    raise SystemExit('Requested GPUs are unavailable. Run inside the allocated GPU job; use check on login nodes.')
PY
fi
"$python_bin" -u scripts/prepare_vr_training.py "${prep[@]}"
exec "$python_bin" "${args[@]}"
)
