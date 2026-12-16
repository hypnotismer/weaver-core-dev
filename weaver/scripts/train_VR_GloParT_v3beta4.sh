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
NGPUS=1
launcher=("$python_bin")
if [[ $GPUS == *,* ]]; then
    IFS=',' read -r -a gpu_ids <<< "$GPUS"
    NGPUS=${#gpu_ids[@]}
    torchrun_bin="$(dirname "$python_bin")/torchrun"
    launcher=("$torchrun_bin" --standalone --nnodes=1 --nproc_per_node="$NGPUS")
fi
# Prepared weights use Weaver's <source>.<md5>.auto.yaml next to the source config.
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
    t_ttbar:Spin0ToTT_VariableMass_WhadOrlep_MX-600to6000_MH-15to250
    t_ttbarlowpt:Spin0ToTT_VariableMass_WhadOrlep_MX-Var_MH-15to6250_LowPt
    t_ttbarhm:Spin0ToTT_VariableMass_WhadOrlep_MX-Var_MH-260to650
    t_hpm2p:DiH1OrHpm_2HDM_HpmToBC_HpmToCS_H1ToBS_HT-600to6000_MH-15to250
    t_hpm2plowpt:DiH1OrHpm_HpmToCSorBC_H1ToBS_MX-Var_MH-15to250_LowPt
    t_hpm2phm:DiH1OrHpm_2HDM_HpmToBC_HpmToCS_H1ToBS_HT-Var_MH-260to650
    t_haa:BulkGravitonToHHTo4A_MX-600to6000_MH-15to250
    t_haalowpt:BulkGravitonToHHTo4A_MX-Var_MH-15to250_LowPt
    t_haahm:BulkGravitonToHHTo4A_MX-Var_MH-260to650
    t_haa4p:H3ToHHToWHorZH_HToAA_MX-600to6000_MH-15to250
    t_haa4phm:H3ToHHToWHorZH_HToAA_MX-Var_MH-260to650
)
data=()
for sample in "${samples[@]}"; do
    data+=("${sample%%:*}:$VR_DATA_DIR/${sample#*:}/*.parquet")
done

# VRslim-v1 SourceInputs maps input0..449 in blocks of 50 and input450..474
# to the ten generator pT bins. Weaver combines globs with the same group name.
qcd_dir="$VR_DATA_DIR/QCD_Pt_170toInf_ptBinned_TuneCP5_13TeV_pythia8"
data+=(
    "t_qcd170to300:$qcd_dir/*_input[0-9]_part*.parquet"
    "t_qcd170to300:$qcd_dir/*_input[1-4][0-9]_part*.parquet"
    "t_qcd300to470:$qcd_dir/*_input[5-9][0-9]_part*.parquet"
    "t_qcd470to600:$qcd_dir/*_input1[0-4][0-9]_part*.parquet"
    "t_qcd600to800:$qcd_dir/*_input1[5-9][0-9]_part*.parquet"
    "t_qcd800to1000:$qcd_dir/*_input2[0-4][0-9]_part*.parquet"
    "t_qcd1000to1400:$qcd_dir/*_input2[5-9][0-9]_part*.parquet"
    "t_qcd1400to1800:$qcd_dir/*_input3[0-4][0-9]_part*.parquet"
    "t_qcd1800to2400:$qcd_dir/*_input3[5-9][0-9]_part*.parquet"
    "t_qcd2400to3200:$qcd_dir/*_input4[0-4][0-9]_part*.parquet"
    "t_qcd3200toinf:$qcd_dir/*_input4[56][0-9]_part*.parquet"
    "t_qcd3200toinf:$qcd_dir/*_input47[0-4]_part*.parquet"
)

# The two explicit lists both cover [0,1]. Split by physical-event hash below.
args=(
    scripts/train_vr_parquet.py --run-mode train,val --train-mode hybrid
    --network-config networks/example_ParticleTransformer2024PlusTagger_unified2_VR.py
    --data-config "$config"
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
            echo "Set data/config through VR_* variables; GPU arguments choose the backend; unsupported option: $arg" >&2; exit 2;;
    esac
done
if [[ ${VR_FULL_EPOCH:-0} != 1 ]]; then
    # Global epoch budgets: 15000*512 training and 1000*512 validation samples.
    # Divide both budgets among ranks; steps are then samples_per_rank / batch_size.
    if [[ $train_steps == false ]]; then args+=(--samples-per-epoch "$(( ${VR_SAMPLES_PER_EPOCH:-7680000} / NGPUS ))"); fi
    if [[ $val_steps == false ]]; then args+=(--samples-per-epoch-val "$(( ${VR_SAMPLES_PER_EPOCH_VAL:-5120000} / NGPUS ))"); fi
fi
if [[ $RUN == run ]]; then
    args+=(--log-file "$output_root/logs/$PREFIX/train.log")
    if [[ ${DISABLE_TENSORBOARD:-false} != true ]]; then args+=(--tensorboard "_$PREFIX"); fi
fi
if [[ $GPUS == cpu ]]; then
    args+=(--gpus '')
elif [[ $GPUS == *,* ]]; then
    args+=(--backend nccl --use-amp)
else
    args+=(--gpus "$GPUS" --use-amp)
fi
args+=("$@")

prep=(--config "$config" --manifest "$manifest" --data-dir "$VR_DATA_DIR"
      --log-file "$output_root/logs/$PREFIX/prepare_weights.log")
if [[ ${VR_REMAKE_WEIGHTS:-0} == 1 ]]; then prep+=(--remake-weights); fi

# train.py appends the rank to its log filename under DDP. Keep dryrun's rank
# logs temporary on the executing node, rather than creating .000 files in weaver.
ddp_log_dir=''
if [[ $RUN == dryrun && $GPUS == *,* ]]; then
    ddp_log_dir=$(mktemp -d "${TMPDIR:-/tmp}/vr_ddp_logs.XXXXXX")
    trap 'rm -rf -- "$ddp_log_dir"' EXIT
    args+=(--log-file "$ddp_log_dir/train.log")
fi
if [[ "$RUN" == dryrun ]]; then
    printf 'Prepare/check: '; printf '%q ' "$python_bin" -u scripts/prepare_vr_training.py "${prep[@]}"; printf '\n'
    printf 'Train: '
    if [[ $GPUS == *,* ]]; then printf 'CUDA_VISIBLE_DEVICES=%q ' "$GPUS"; fi
    printf '%q ' "${launcher[@]}" "${args[@]}"; printf '\n'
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
# Prepare and verify the shared auto YAML once, before spawning distributed ranks.
"$python_bin" -u scripts/prepare_vr_training.py "${prep[@]}"
if [[ $GPUS == *,* ]]; then export CUDA_VISIBLE_DEVICES="$GPUS"; fi
if [[ -n $ddp_log_dir ]]; then
    "${launcher[@]}" "${args[@]}"
else
    exec "${launcher[@]}" "${args[@]}"
fi
)
