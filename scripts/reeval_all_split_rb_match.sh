#!/usr/bin/env bash
set -e

cd /home/user/sionna
export PYTHONPATH=$PWD

mkdir -p ./results/eval

EVAL_SCRIPT="./scripts/eval_gnn_final.py"

STATIC_VAL_NPZ="./cf_data/static/val/static_val_b1_2000.npz"
STATIC_STATS="./cf_data/static/train/static_train_b1_10000.npz"

TRAJ_VAL_PREFIX="./cf_data/traj/val/traj_val_b1_2000"
TRAJ_STATS="./cf_data/traj/train/traj_train_b1_10000.part000.npz"

echo "========== Re-eval Static split results =========="

for SPLIT in iid noniid_beta noniid_priority
do
    echo ""
    echo "========== Eval Static split=${SPLIT} =========="

    PYTHONPATH=$PWD python ${EVAL_SCRIPT} \
      --model_type priority_power \
      --checkpoint ./checkpoints/split_static_${SPLIT}_flgnn.pt \
      --npz ${STATIC_VAL_NPZ} \
      --stats_from ${STATIC_STATS} \
      --out_csv ./results/eval/static_${SPLIT}_priority_power_samples.csv \
      --out_json ./results/eval/static_${SPLIT}_priority_power_summary.json \
      --hidden 64 \
      --topL_edges 8 \
      --use_repair \
      --repair_passes 3 \
      --repair_top_unscheduled 8 \
      --pmax 0.1 \
      --residual_scale 0.35 \
      --base_power_mode half \
      --base_power_value 0.5 \
      --device cuda
done


echo ""
echo "========== Re-eval Trajectory split results =========="

for SPLIT in parts iid noniid_beta noniid_priority
do
    echo ""
    echo "========== Eval Trajectory split=${SPLIT} =========="

    PYTHONPATH=$PWD python ${EVAL_SCRIPT} \
      --model_type priority_power \
      --checkpoint ./checkpoints/split_traj_${SPLIT}_flgnn.pt \
      --prefix ${TRAJ_VAL_PREFIX} \
      --stats_from ${TRAJ_STATS} \
      --out_csv ./results/eval/traj_${SPLIT}_priority_power_samples.csv \
      --out_json ./results/eval/traj_${SPLIT}_priority_power_summary.json \
      --hidden 64 \
      --topL_edges 8 \
      --use_repair \
      --repair_passes 3 \
      --repair_top_unscheduled 8 \
      --pmax 0.1 \
      --residual_scale 0.35 \
      --base_power_mode half \
      --base_power_value 0.5 \
      --device cuda
done

echo ""
echo "========== Re-eval finished =========="
