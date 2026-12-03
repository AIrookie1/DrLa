#!/usr/bin/env bash
set -euo pipefail

data_root=${1:?Usage: run.sh DATA_ROOT [CONFIG] [SHOTS...]}
config=${2:-vit_b16_ep30}
shift "$(( $# < 2 ? $# : 2 ))"
if (( $# == 0 )); then
    set -- 1 16
fi

for shots in "$@"; do
    for seed in 1 2 3; do
        bash scripts/drla/train.sh "$data_root" "$shots" "$config" "$seed"
    done
done
bash scripts/drla/run_eval.sh "$data_root" "$config" "$@"
