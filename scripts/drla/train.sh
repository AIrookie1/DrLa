#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    echo 'Usage: train.sh DATA_ROOT SHOTS [CONFIG] [SEED] [CONFIG_OVERRIDES...]' >&2
    exit 2
fi

data_root=$1
shots=$2
config=${3:-vit_b16_ep30}
seed=${4:-1}
shift "$(( $# < 4 ? $# : 4 ))"
model_dir=${DRLA_OUTPUT_ROOT:-output}/imagenet/DrLa/${config}_${shots}shots/seed${seed}

"${PYTHON:-python}" train.py \
    --root "$data_root" \
    --dataset-config-file configs/datasets/imagenet.yaml \
    --config-file "configs/trainers/DrLa/$config.yaml" \
    --output-dir "$model_dir" \
    --seed "$seed" \
    DATASET.NUM_SHOTS "$shots" "$@"
