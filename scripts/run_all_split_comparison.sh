#!/usr/bin/env bash
set -e

cd /home/user/sionna
export PYTHONPATH=$PWD

mkdir -p ./checkpoints
mkdir -p ./results
mkdir -p ./results/eval
mkdir -p ./results/thesis_tables

STATIC_TRAIN_SCRIPT="./scripts/trainers/train_fl_priority_power.py"
TRAJ_TRAIN_SCRIPT="./scripts/trainers/train_fl_traj_priority_power.py"
EVAL_SCRIPT="./scripts/eval_gnn_final.py"

STATIC_TRAIN_NPZ="./cf_data/static/train/static_train_b1_10000.npz"
STATIC_VAL_NPZ="./cf_data/static/val/static_val_b1_2000.npz"

TRAJ_TRAIN_PREFIX="./cf_data/traj/train/traj_train_b1_10000"
TRAJ_VAL_PREFIX="./cf_data/traj/val/traj_val_b1_2000"
TRAJ_STATS="./cf_data/traj/train/traj_train_b1_10000.part000.npz"

echo "========== Static FL split comparison =========="

for SPLIT in iid noniid_beta noniid_priority
do
    echo ""
    echo "========== Train Static split=${SPLIT} =========="

    PYTHONPATH=$PWD python ${STATIC_TRAIN_SCRIPT} \
      --npz ${STATIC_TRAIN_NPZ} \
      --out ./checkpoints/split_static_${SPLIT}_flgnn.pt \
      --history_csv ./results/split_static_${SPLIT}_history.csv \
      --stats_from ${STATIC_TRAIN_NPZ} \
      --topL_edges 8 \
      --scheduled_bonus 1.0 \
      --hidden 64 \
      --num_clients 5 \
      --rounds 40 \
      --local_epochs 1 \
      --batch_size 8 \
      --lr 1e-3 \
      --weight_decay 1e-5 \
      --val_ratio 0.2 \
      --split_mode ${SPLIT} \
      --lambda_priority 1.0 \
      --lambda_power 3.0 \
      --lambda_idle_zero 1.0 \
      --lambda_sum 0.2 \
      --lambda_var 1.0 \
      --base_power_mode half \
      --base_power_value 0.5 \
      --residual_scale 0.35 \
      --power_warmup_rounds 8 \
      --seed 1234

    echo ""
    echo "========== Eval Static split=${SPLIT} =========="

    PYTHONPATH=$PWD python ${EVAL_SCRIPT} \
      --model_type priority_power \
      --checkpoint ./checkpoints/split_static_${SPLIT}_flgnn.pt \
      --npz ${STATIC_VAL_NPZ} \
      --stats_from ${STATIC_TRAIN_NPZ} \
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
echo "========== Trajectory FL split comparison =========="

for SPLIT in parts iid noniid_beta noniid_priority
do
    echo ""
    echo "========== Train Trajectory split=${SPLIT} =========="

    PYTHONPATH=$PWD python ${TRAJ_TRAIN_SCRIPT} \
      --train_prefix ${TRAJ_TRAIN_PREFIX} \
      --out ./checkpoints/split_traj_${SPLIT}_flgnn.pt \
      --stats_from ${TRAJ_STATS} \
      --history_csv ./results/split_traj_${SPLIT}_history.csv \
      --hidden 64 \
      --pmax 0.1 \
      --split_mode ${SPLIT} \
      --num_clients 10 \
      --rounds 40 \
      --clients_per_round 5 \
      --local_epochs 1 \
      --batch_size 8 \
      --lr 1e-3 \
      --weight_decay 1e-5 \
      --base_power_mode half \
      --base_power_value 0.5 \
      --residual_scale 0.35 \
      --power_warmup_rounds 8 \
      --lambda_priority 1.0 \
      --lambda_power 3.0 \
      --lambda_idle_zero 1.0 \
      --lambda_sum 0.2 \
      --lambda_var 1.0 \
      --seed 1234 \
      --device cuda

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
echo "========== All split comparison finished =========="
