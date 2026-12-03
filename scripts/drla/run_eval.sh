#!/usr/bin/env bash
set -euo pipefail

data_root=${1:?Usage: run_eval.sh DATA_ROOT [CONFIG] [SHOTS...]}
config=${2:-vit_b16_ep30}
shift "$(( $# < 2 ? $# : 2 ))"
if (( $# == 0 )); then
    set -- 1 16
fi

for shots in "$@"; do
    for seed in 1 2 3; do
        model_dir=${DRLA_OUTPUT_ROOT:-output}/imagenet/DrLa/${config}_${shots}shots/seed${seed}
        bash scripts/drla/eval.sh "$data_root" "$config" "$model_dir" \
            --seed "$seed" DATASET.NUM_SHOTS "$shots"
    done
done
