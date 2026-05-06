#!/usr/bin/env bash
set -e

export PYTHONPATH=.

mkdir -p ./cf_data/results
mkdir -p ./cf_data/models

OUT=./cf_data/results/eval_results.csv

# 重新產生乾淨結果表
rm -f $OUT

# ============================================================
# Static test data
# ============================================================

STATIC_TEST=./cf_data/labeled/b1_static_test_N2000_seed9999.npz
STATIC_STATS=./cf_data/labeled/b1_static_train_N10000_seed1234.npz

# ============================================================
# Traj test data
# ============================================================

TRAJ_TEST_PREFIX=./cf_data/traj_labeled/b1_traj_test_N2000_T10
TRAJ_STATS=./cf_data/traj_labeled/b1_traj_train_N10000_T10.part000.npz


# ============================================================
# 1. Static + PriorityGNN
# ============================================================

python scripts/eval/evaluate_gnn_fl.py \
  --dataset_name static \
  --model_name Static-PriorityGNN-IID \
  --model_type priority \
  --split_mode iid \
  --model_path ./cf_data/models/fl_static_priority_iid_N10000_C5_R20.pth \
  --test_data $STATIC_TEST \
  --stats_from $STATIC_STATS \
  --out_csv $OUT \
  --sr_power_mode wmmse

python scripts/eval/evaluate_gnn_fl.py \
  --dataset_name static \
  --model_name Static-PriorityGNN-NonIID-beta \
  --model_type priority \
  --split_mode noniid_beta \
  --model_path ./cf_data/models/fl_static_priority_noniid_beta_N10000_C5_R20.pth \
  --test_data $STATIC_TEST \
  --stats_from $STATIC_STATS \
  --out_csv $OUT \
  --sr_power_mode wmmse

python scripts/eval/evaluate_gnn_fl.py \
  --dataset_name static \
  --model_name Static-PriorityGNN-NonIID-priority \
  --model_type priority \
  --split_mode noniid_priority \
  --model_path ./cf_data/models/fl_static_priority_noniid_priority_N10000_C5_R20.pth \
  --test_data $STATIC_TEST \
  --stats_from $STATIC_STATS \
  --out_csv $OUT \
  --sr_power_mode wmmse


# ============================================================
# 2. Static + PriorityPowerGNN
# ============================================================

python scripts/eval/evaluate_gnn_fl.py \
  --dataset_name static \
  --model_name Static-PriorityPowerGNN-IID \
  --model_type priority_power \
  --split_mode iid \
  --model_path ./cf_data/models/fl_static_priority_power_iid_N10000_C5_R20.pth \
  --test_data $STATIC_TEST \
  --stats_from $STATIC_STATS \
  --out_csv $OUT \
  --sr_power_mode pred

python scripts/eval/evaluate_gnn_fl.py \
  --dataset_name static \
  --model_name Static-PriorityPowerGNN-NonIID-beta \
  --model_type priority_power \
  --split_mode noniid_beta \
  --model_path ./cf_data/models/fl_static_priority_power_noniid_beta_N10000_C5_R20.pth \
  --test_data $STATIC_TEST \
  --stats_from $STATIC_STATS \
  --out_csv $OUT \
  --sr_power_mode pred

python scripts/eval/evaluate_gnn_fl.py \
  --dataset_name static \
  --model_name Static-PriorityPowerGNN-NonIID-priority \
  --model_type priority_power \
  --split_mode noniid_priority \
  --model_path ./cf_data/models/fl_static_priority_power_noniid_priority_N10000_C5_R20.pth \
  --test_data $STATIC_TEST \
  --stats_from $STATIC_STATS \
  --out_csv $OUT \
  --sr_power_mode pred


# ============================================================
# 3. Traj + PriorityGNN
# ============================================================

python scripts/eval/evaluate_gnn_fl.py \
  --dataset_name traj \
  --model_name Traj-PriorityGNN-IID \
  --model_type priority \
  --split_mode iid \
  --model_path ./cf_data/models/fl_traj_priority_iid_N10000_T10_C5_R20.pth \
  --test_data $TRAJ_TEST_PREFIX \
  --stats_from $TRAJ_STATS \
  --out_csv $OUT \
  --sr_power_mode wmmse

python scripts/eval/evaluate_gnn_fl.py \
  --dataset_name traj \
  --model_name Traj-PriorityGNN-NonIID-beta \
  --model_type priority \
  --split_mode noniid_beta \
  --model_path ./cf_data/models/fl_traj_priority_noniid_beta_N10000_T10_C5_R20.pth \
  --test_data $TRAJ_TEST_PREFIX \
  --stats_from $TRAJ_STATS \
  --out_csv $OUT \
  --sr_power_mode wmmse

python scripts/eval/evaluate_gnn_fl.py \
  --dataset_name traj \
  --model_name Traj-PriorityGNN-NonIID-priority \
  --model_type priority \
  --split_mode noniid_priority \
  --model_path ./cf_data/models/fl_traj_priority_noniid_priority_N10000_T10_C5_R20.pth \
  --test_data $TRAJ_TEST_PREFIX \
  --stats_from $TRAJ_STATS \
  --out_csv $OUT \
  --sr_power_mode wmmse


# ============================================================
# 4. Traj + PriorityPowerGNN
# ============================================================

python scripts/eval/evaluate_gnn_fl.py \
  --dataset_name traj \
  --model_name Traj-PriorityPowerGNN-IID \
  --model_type priority_power \
  --split_mode iid \
  --model_path ./cf_data/models/fl_traj_priority_power_iid_N10000_T10_C5_R20.pth \
  --test_data $TRAJ_TEST_PREFIX \
  --stats_from $TRAJ_STATS \
  --out_csv $OUT \
  --sr_power_mode pred

python scripts/eval/evaluate_gnn_fl.py \
  --dataset_name traj \
  --model_name Traj-PriorityPowerGNN-NonIID-beta \
  --model_type priority_power \
  --split_mode noniid_beta \
  --model_path ./cf_data/models/fl_traj_priority_power_noniid_beta_N10000_T10_C5_R20.pth \
  --test_data $TRAJ_TEST_PREFIX \
  --stats_from $TRAJ_STATS \
  --out_csv $OUT \
  --sr_power_mode pred

python scripts/eval/evaluate_gnn_fl.py \
  --dataset_name traj \
  --model_name Traj-PriorityPowerGNN-NonIID-priority \
  --model_type priority_power \
  --split_mode noniid_priority \
  --model_path ./cf_data/models/fl_traj_priority_power_noniid_priority_N10000_T10_C5_R20.pth \
  --test_data $TRAJ_TEST_PREFIX \
  --stats_from $TRAJ_STATS \
  --out_csv $OUT \
  --sr_power_mode pred


echo "Done. Results saved to $OUT"