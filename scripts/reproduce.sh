#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

out=outputs
base_name=e1_201907_H24_K6_d64
baseline_dir=$out/baselines
seeds=(1 2 3 42)

case "${1:-}" in
    base) target=$out/final ;;
    baselines) target=$baseline_dir ;;
    point-rules) target=$out/point_rules.csv ;;
    losses) target=$out/e2_shift ;;
    shift) target=$out/regime_aug ;;
    *) echo "Usage: bash scripts/reproduce.sh {base|baselines|point-rules|losses|shift}" >&2; exit 2 ;;
esac

if [[ -e "$target" ]]; then
    echo "Output already exists at $target. Use a fresh checkout or move it before rerunning." >&2
    exit 1
fi

for input in data/processed/{graphs,month_201907,month_202005,month_202006}.npz; do
    if [[ ! -f "$input" ]]; then
        echo "Missing $input. Extract the processed archive at the repository root." >&2
        exit 1
    fi
done

if [[ "$1" == point-rules || "$1" == shift ]]; then
    required=("$baseline_dir"/{dcrnn,agcrn}_k1000_H24_K6_seed1.pt)
    if [[ "$1" == point-rules ]]; then
        required+=("$out/final/${base_name}_seed2_residual.pt")
    else
        required+=("$baseline_dir/odformer_C48_H24_K6_seed1.pt")
    fi
    for ckpt in "${required[@]}"; do
        if [[ ! -f "$ckpt" ]]; then
            echo "Missing $ckpt. Follow the training order in README.md." >&2
            exit 1
        fi
    done
fi

train_isa() {
    local folder=$1
    shift
    for seed in "${seeds[@]}"; do
        python scripts/train_isa_od.py --head-mode residual --d-model 64 \
            --H 24 --K 6 --batch-size 4 --lr 0.0005 --weight-decay 0.0001 \
            --epochs 200 --patience 25 --seed "$seed" --save --out "$folder" "$@"
    done
}

evaluate_isa() {
    local folder=$1 suffix=$2 month=$3
    shift 3
    for seed in "${seeds[@]}"; do
        python scripts/eval_recal.py --test-key "$month" \
            --ckpt "$folder/${base_name}_seed${seed}${suffix}_residual.pt" \
            --out "$folder/transfer_${month}_seed${seed}${suffix}.json" "$@"
    done
}

evaluate_baseline() {
    local model=$1 checkpoint=$2 month=$3
    shift 3
    python scripts/eval_baseline_shift.py --model "$model" --test-key "$month" \
        --ckpt "$baseline_dir/${checkpoint}_seed1.pt" "$@"
}

case "$1" in
    base)
        train_isa "$out/final"
        for month in 202005 202006; do
            evaluate_isa "$out/final" "" "$month" --no-recal
        done
        ;;
    baselines)
        for model in dcrnn agcrn cnn2d vector_lstm; do
            python "scripts/train_baseline_${model}.py" --seed 1 --save
        done
        python scripts/train_baseline_odformer.py --channels 48 --batch-size 1 --seed 1 --save
        for model in dcrnn agcrn; do
            evaluate_baseline "$model" "${model}_k1000_H24_K6" 201907
        done
        evaluate_baseline odformer odformer_C48_H24_K6 201907 --batch-size 1
        evaluate_baseline cnn2d cnn2d_H24_K6_h64 201907
        evaluate_baseline vector_lstm vector_lstm_h32_H24_K6 201907 --hidden 32
        ;;
    point-rules)
        python scripts/point_rules.py
        ;;
    losses)
        for mode in drop zeros ones midpoint; do
            train_isa "$out/e2_shift" --loss-mode "$mode"
        done
        evaluate_isa "$out/e2_shift" _drop 202005 --no-recal
        ;;
    shift)
        train_isa "$out/regime_aug" --regime-aug 1.1
        for month in 201907 202005 202006; do
            evaluate_isa "$out/regime_aug" "" "$month"
            python scripts/floors_windowed.py --test-key "$month" --h1
            if [[ "$month" != 201907 ]]; then
                for model in dcrnn agcrn; do
                    evaluate_baseline "$model" "${model}_k1000_H24_K6" "$month"
                done
                evaluate_baseline odformer odformer_C48_H24_K6 "$month" --batch-size 1
            fi
        done
        ;;
esac
