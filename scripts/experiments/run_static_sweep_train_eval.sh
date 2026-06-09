#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Static UE Sweep Training + Evaluation
# U = 20, 40, 60, 80
# Assumes data already generated and labeled by run_overloaded_data.sh
# ============================================================

export PYTHONPATH=.

# ----------------------------
# Switches
# ----------------------------
DO_TRAIN_PRIORITY_POWER=1
DO_TRAIN_PRIORITY=1
DO_EVAL=1

# ----------------------------
# Experiment settings
# ----------------------------
U_LIST=(20 40 60 80)

TRAIN_DROPS=3000
TEST_DROPS=1000

TRAIN_SEED=1234
TEST_SEED=9999

K=20
Q=2
TOPL=8
CA=16

CLIENTS=5
ROUNDS=20
LOCAL_EPOCHS=1
BATCH_SIZE=8

# ----------------------------
# Paths
# ----------------------------
LABELED_DIR="./cf_data/overload/labeled"
MODEL_DIR="./cf_data/overload/models"
RESULT_DIR="./cf_data/overload/results"

mkdir -p "${MODEL_DIR}"
mkdir -p "${RESULT_DIR}"

# ============================================================
# 1. Train Static PriorityPowerGNN
# ============================================================

if [ "${DO_TRAIN_PRIORITY_POWER}" -eq 1 ]; then
  echo "============================================================"
  echo "Step 1: Train Static PriorityPowerGNN for UE sweep"
  echo "============================================================"

  for U in "${U_LIST[@]}"
  do
    TRAIN_NPZ="${LABELED_DIR}/b1_U${U}_train_N${TRAIN_DROPS}_seed${TRAIN_SEED}.npz"
    OUT_MODEL="${MODEL_DIR}/fl_static_U${U}_priority_power_iid_N${TRAIN_DROPS}_C${CLIENTS}_R${ROUNDS}.pth"

    echo ""
    echo "========== Train PriorityPowerGNN | U=${U} =========="

    PYTHONPATH=. python scripts/trainers/train_fl_priority_power.py \
      --npz "${TRAIN_NPZ}" \
      --out "${OUT_MODEL}" \
      --stats_from "${TRAIN_NPZ}" \
      --num_clients "${CLIENTS}" \
      --rounds "${ROUNDS}" \
      --local_epochs "${LOCAL_EPOCHS}" \
      --batch_size "${BATCH_SIZE}" \
      --split_mode iid
  done
fi


# ============================================================
# 2. Train Static PriorityGNN
# ============================================================

if [ "${DO_TRAIN_PRIORITY}" -eq 1 ]; then
  echo "============================================================"
  echo "Step 2: Train Static PriorityGNN for UE sweep"
  echo "============================================================"

  for U in "${U_LIST[@]}"
  do
    TRAIN_NPZ="${LABELED_DIR}/b1_U${U}_train_N${TRAIN_DROPS}_seed${TRAIN_SEED}.npz"
    OUT_MODEL="${MODEL_DIR}/fl_static_U${U}_priority_iid_N${TRAIN_DROPS}_C${CLIENTS}_R${ROUNDS}.pth"

    echo ""
    echo "========== Train PriorityGNN | U=${U} =========="

    PYTHONPATH=. python scripts/trainers/train_fl_priority.py \
      --npz "${TRAIN_NPZ}" \
      --out "${OUT_MODEL}" \
      --stats_from "${TRAIN_NPZ}" \
      --num_clients "${CLIENTS}" \
      --rounds "${ROUNDS}" \
      --local_epochs "${LOCAL_EPOCHS}" \
      --batch_size "${BATCH_SIZE}" \
      --split_mode iid
  done
fi


# ============================================================
# 3. Evaluate Static UE Sweep
# ============================================================

if [ "${DO_EVAL}" -eq 1 ]; then
  echo "============================================================"
  echo "Step 3: Evaluate Static UE Sweep"
  echo "============================================================"

  OUT_CSV="${RESULT_DIR}/eval_static_ue_sweep.csv"
  rm -f "${OUT_CSV}"

  for U in "${U_LIST[@]}"
  do
    TRAIN_NPZ="${LABELED_DIR}/b1_U${U}_train_N${TRAIN_DROPS}_seed${TRAIN_SEED}.npz"
    TEST_NPZ="${LABELED_DIR}/b1_U${U}_test_N${TEST_DROPS}_seed${TEST_SEED}.npz"

    if [ "${DO_TRAIN_PRIORITY_POWER}" -eq 1 ]; then
      echo ""
      echo "========== Eval PriorityPowerGNN | U=${U} =========="

      PYTHONPATH=. python scripts/eval/evaluate_gnn_fl.py \
        --dataset_name static_U${U} \
        --model_name Static-U${U}-PriorityPowerGNN-IID \
        --model_type priority_power \
        --split_mode iid \
        --model_path "${MODEL_DIR}/fl_static_U${U}_priority_power_iid_N${TRAIN_DROPS}_C${CLIENTS}_R${ROUNDS}.pth" \
        --test_data "${TEST_NPZ}" \
        --stats_from "${TRAIN_NPZ}" \
        --out_csv "${OUT_CSV}" \
        --sr_power_mode pred \
        --K "${K}" \
        --Q "${Q}" \
        --TopL "${TOPL}" \
        --Ca "${CA}"
    fi

    if [ "${DO_TRAIN_PRIORITY}" -eq 1 ]; then
      echo ""
      echo "========== Eval PriorityGNN | U=${U} =========="

      PYTHONPATH=. python scripts/eval/evaluate_gnn_fl.py \
        --dataset_name static_U${U} \
        --model_name Static-U${U}-PriorityGNN-IID \
        --model_type priority \
        --split_mode iid \
        --model_path "${MODEL_DIR}/fl_static_U${U}_priority_iid_N${TRAIN_DROPS}_C${CLIENTS}_R${ROUNDS}.pth" \
        --test_data "${TEST_NPZ}" \
        --stats_from "${TRAIN_NPZ}" \
        --out_csv "${OUT_CSV}" \
        --sr_power_mode wmmse \
        --K "${K}" \
        --Q "${Q}" \
        --TopL "${TOPL}" \
        --Ca "${CA}"
    fi
  done

  echo ""
  echo "Saved evaluation result to:"
  echo "${OUT_CSV}"
fi


echo ""
echo "============================================================"
echo "Static UE Sweep Training + Evaluation Finished"
echo "Models : ${MODEL_DIR}"
echo "Results: ${RESULT_DIR}"
echo "============================================================"