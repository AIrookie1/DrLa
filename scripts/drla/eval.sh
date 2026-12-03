#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 )); then
    echo 'Usage: eval.sh DATA_ROOT CONFIG MODEL_DIR [EVAL_ARGS...]' >&2
    exit 2
fi

data_root=$1
config=$2
model_dir=$3
shift 3

checkpoint_dir=$model_dir/prompt_learner
epoch_option=()
if [[ -f "$checkpoint_dir/checkpoint" ]]; then
    checkpoint=$(<"$checkpoint_dir/checkpoint")
    if [[ "$checkpoint" =~ ^model\.pth\.tar-([0-9]+)$ && -f "$checkpoint_dir/$checkpoint" ]]; then
        epoch_option=(--load-epoch "${BASH_REMATCH[1]}")
    fi
fi
ood_root_option=()
if [[ -n "${DRLA_OOD_ROOT:-}" ]]; then
    ood_root_option=(--ood-root "$DRLA_OOD_ROOT")
fi

MPLBACKEND=${MPLBACKEND:-Agg} "${PYTHON:-python}" eval_ood_detection.py \
    --root "$data_root" \
    "${ood_root_option[@]}" \
    --dataset-config-file configs/datasets/imagenet.yaml \
    --config-file "configs/trainers/DrLa/$config.yaml" \
    --output-dir "$model_dir/eval" \
    --model-dir "$model_dir" \
    --batch-size "${DRLA_EVAL_BATCH_SIZE:-128}" \
    "${epoch_option[@]}" "$@"
