#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

# ============================================================
# Trajectory UE Sweep Experiment
# U = 20, 40, 60, 80
# T = 10
#
# train_drops = 300  -> 3000 graph samples per U
# test_drops  = 100  -> 1000 graph samples per U
#
# Pipeline:
#   1. Generate raw trajectory data
#   2. Teacher labeling
#   3. Train Trajectory PriorityPowerGNN
#   4. Optional: Train Trajectory PriorityGNN
#   5. Evaluate trajectory UE sweep
#   6. Plot Static + Trajectory UE sweep figures
# ============================================================

export PYTHONPATH=.

# ============================================================
# Switches
# ============================================================
# 你目前已經有 cf_data/traj_sweep/raw，所以預設不重新產生 raw data
DO_GENERATE=0

# 對現有 raw data 做 teacher labeling
DO_LABEL=0

# 訓練 PriorityPowerGNN
DO_TRAIN_PRIORITY_POWER=1

# 是否也訓練 PriorityGNN
# 若你想同時比較 PriorityGNN vs PriorityPowerGNN，改成 1
DO_TRAIN_PRIORITY=1

# 評估 PriorityPowerGNN
DO_EVAL_PRIORITY_POWER=1

# 評估 PriorityGNN
# 若 DO_TRAIN_PRIORITY=1 且模型已存在，可改成 1
DO_EVAL_PRIORITY=1

# 畫圖
DO_PLOT=1

# ============================================================
# Device control
# ============================================================
# Sionna channel generation 若 GPU 會 JIT failed，設成 1 使用 CPU
# 如果你已經修好 TensorFlow/Sionna GPU，可以改成 0
USE_CPU_FOR_SIONNA=1

# Labeling 主要是 NumPy / baseline，建議用 CPU
USE_CPU_FOR_LABELING=1

# PyTorch GNN 訓練與 evaluation 是否允許用 GPU
USE_GPU_FOR_TRAINING=1

# ============================================================
# Basic experiment settings
# ============================================================
U_LIST=(20 40 60 80)

T=10
TRAIN_DROPS=300
TEST_DROPS=100
CHUNK=100

TRAIN_SEED=1234
TEST_SEED=9999

N_AP=64
M=4

K=20
Q=2
TOPL=8
CA=16

ROUNDS=20
CLIENTS=5
CLIENTS_PER_ROUND=5
LOCAL_EPOCHS=1
BATCH_SIZE=8

# ============================================================
# Paths
# ============================================================
RAW_DIR="./cf_data/traj_sweep/raw"
LABELED_DIR="./cf_data/traj_sweep/labeled"
MODEL_DIR="./cf_data/traj_sweep/models"
RESULT_DIR="./cf_data/traj_sweep/results"
FIG_DIR="./cf_data/traj_sweep/results/figures"

STATIC_SWEEP_CSV="./cf_data/overload/results/eval_static_ue_sweep.csv"

mkdir -p "${RAW_DIR}"
mkdir -p "${LABELED_DIR}"
mkdir -p "${MODEL_DIR}"
mkdir -p "${RESULT_DIR}"
mkdir -p "${FIG_DIR}"

# ============================================================
# Required scripts check
# ============================================================
REQUIRED_SCRIPTS=(
  "scripts/experiments/generate_traj_custom.py"
  "scripts/experiments/label_teacher_b1_custom.py"
  "scripts/trainers/train_fl_traj_priority_power.py"
  "scripts/eval/evaluate_gnn_fl.py"
  "scripts/eval/plot_ue_sweep_compare.py"
)

for s in "${REQUIRED_SCRIPTS[@]}"
do
  if [ ! -f "$s" ]; then
    echo "[ERROR] Missing required script: $s"
    exit 1
  fi
done

if [ "${DO_TRAIN_PRIORITY}" -eq 1 ] || [ "${DO_EVAL_PRIORITY}" -eq 1 ]; then
  if [ ! -f "scripts/trainers/train_fl_traj_priority.py" ]; then
    echo "[ERROR] Missing script: scripts/trainers/train_fl_traj_priority.py"
    exit 1
  fi
fi

# ============================================================
# Helper functions
# ============================================================

set_cpu_for_sionna_if_needed() {
  if [ "${USE_CPU_FOR_SIONNA}" -eq 1 ]; then
    export CUDA_VISIBLE_DEVICES=-1
    echo ">>> Sionna generation device: CPU"
  else
    unset CUDA_VISIBLE_DEVICES || true
    echo ">>> Sionna generation device: GPU allowed"
  fi
}

set_cpu_for_labeling_if_needed() {
  if [ "${USE_CPU_FOR_LABELING}" -eq 1 ]; then
    export CUDA_VISIBLE_DEVICES=-1
    echo ">>> Labeling device: CPU"
  else
    unset CUDA_VISIBLE_DEVICES || true
    echo ">>> Labeling device: GPU allowed"
  fi
}

set_gpu_for_training_if_needed() {
  if [ "${USE_GPU_FOR_TRAINING}" -eq 1 ]; then
    unset CUDA_VISIBLE_DEVICES || true
    echo ">>> PyTorch training/evaluation device: GPU allowed"

    python - <<'PY'
import torch
print(">>> torch.cuda.is_available() =", torch.cuda.is_available())
if torch.cuda.is_available():
    print(">>> GPU =", torch.cuda.get_device_name(0))
PY

  else
    export CUDA_VISIBLE_DEVICES=-1
    echo ">>> PyTorch training/evaluation device: CPU"
  fi
}

check_part_files_exist() {
  local prefix="$1"
  local files=( "${prefix}".part*.npz )

  if [ "${#files[@]}" -eq 0 ]; then
    echo "[ERROR] No part files found for prefix:"
    echo "        ${prefix}"
    exit 1
  fi
}

print_config() {
  echo "============================================================"
  echo "Trajectory UE Sweep Config"
  echo "U_LIST=${U_LIST[*]}"
  echo "T=${T}"
  echo "TRAIN_DROPS=${TRAIN_DROPS} -> graph samples = $((TRAIN_DROPS*T))"
  echo "TEST_DROPS=${TEST_DROPS} -> graph samples = $((TEST_DROPS*T))"
  echo "K=${K}, Q=${Q}, K*Q=$((K*Q))"
  echo "N_AP=${N_AP}, M=${M}, TOPL=${TOPL}, CA=${CA}"
  echo "ROUNDS=${ROUNDS}, CLIENTS=${CLIENTS}, CLIENTS_PER_ROUND=${CLIENTS_PER_ROUND}"
  echo "LOCAL_EPOCHS=${LOCAL_EPOCHS}, BATCH_SIZE=${BATCH_SIZE}"
  echo "RAW_DIR=${RAW_DIR}"
  echo "LABELED_DIR=${LABELED_DIR}"
  echo "MODEL_DIR=${MODEL_DIR}"
  echo "RESULT_DIR=${RESULT_DIR}"
  echo "FIG_DIR=${FIG_DIR}"
  echo "STATIC_SWEEP_CSV=${STATIC_SWEEP_CSV}"
  echo "============================================================"
}

print_config

# ============================================================
# 1. Generate raw trajectory data
# ============================================================
if [ "${DO_GENERATE}" -eq 1 ]; then
  echo ""
  echo "============================================================"
  echo "Step 1: Generate raw trajectory data"
  echo "============================================================"

  set_cpu_for_sionna_if_needed

  for U in "${U_LIST[@]}"
  do
    TRAIN_PREFIX="${RAW_DIR}/traj_U${U}_train_N$((TRAIN_DROPS*T))_T${T}"
    TEST_PREFIX="${RAW_DIR}/traj_U${U}_test_N$((TEST_DROPS*T))_T${T}"

    TRAIN_CHECK=( "${TRAIN_PREFIX}".part*.npz )
    TEST_CHECK=( "${TEST_PREFIX}".part*.npz )

    if [ "${#TRAIN_CHECK[@]}" -gt 0 ] && [ "${#TEST_CHECK[@]}" -gt 0 ]; then
      echo ""
      echo "[Skip] Raw trajectory data already exists for U=${U}"
      echo "       ${TRAIN_PREFIX}.part*.npz"
      echo "       ${TEST_PREFIX}.part*.npz"
      continue
    fi

    echo ""
    echo "========== Generate Traj Raw Data | U=${U} =========="

    python -u scripts/experiments/generate_traj_custom.py \
      --ofdm center \
      --adj_mode topL \
      --topL "${TOPL}" \
      --T "${T}" \
      --train_drops "${TRAIN_DROPS}" \
      --test_drops "${TEST_DROPS}" \
      --chunk "${CHUNK}" \
      --train_seed "${TRAIN_SEED}" \
      --test_seed "${TEST_SEED}" \
      --train_prefix "${TRAIN_PREFIX}" \
      --test_prefix "${TEST_PREFIX}" \
      --n_ue "${U}" \
      --n_ap "${N_AP}" \
      --M "${M}" \
      --K "${K}" \
      --Q "${Q}" \
      --TopL "${TOPL}" \
      --Ca "${CA}"
  done
fi

# ============================================================
# 2. Teacher labeling
# ============================================================
if [ "${DO_LABEL}" -eq 1 ]; then
  echo ""
  echo "============================================================"
  echo "Step 2: Teacher labeling"
  echo "============================================================"

  set_cpu_for_labeling_if_needed

  for U in "${U_LIST[@]}"
  do
    TRAIN_PREFIX="${RAW_DIR}/traj_U${U}_train_N$((TRAIN_DROPS*T))_T${T}"
    TEST_PREFIX="${RAW_DIR}/traj_U${U}_test_N$((TEST_DROPS*T))_T${T}"

    check_part_files_exist "${TRAIN_PREFIX}"
    check_part_files_exist "${TEST_PREFIX}"

    echo ""
    echo "========== Label Traj Train | U=${U} =========="

    for f in "${TRAIN_PREFIX}".part*.npz
    do
      base=$(basename "$f")
      out_file="${LABELED_DIR}/b1_${base}"

      if [ -f "${out_file}" ]; then
        echo "[Skip] Labeled train part exists: ${out_file}"
        continue
      fi

      python -u scripts/experiments/label_teacher_b1_custom.py \
        --base_npz "$f" \
        --out_npz "${out_file}" \
        --seed "${TRAIN_SEED}" \
        --n_ue "${U}" \
        --n_ap "${N_AP}" \
        --M "${M}" \
        --K "${K}" \
        --Q "${Q}" \
        --TopL "${TOPL}" \
        --Ca "${CA}"
    done

    echo ""
    echo "========== Label Traj Test | U=${U} =========="

    for f in "${TEST_PREFIX}".part*.npz
    do
      base=$(basename "$f")
      out_file="${LABELED_DIR}/b1_${base}"

      if [ -f "${out_file}" ]; then
        echo "[Skip] Labeled test part exists: ${out_file}"
        continue
      fi

      python -u scripts/experiments/label_teacher_b1_custom.py \
        --base_npz "$f" \
        --out_npz "${out_file}" \
        --seed "${TEST_SEED}" \
        --n_ue "${U}" \
        --n_ap "${N_AP}" \
        --M "${M}" \
        --K "${K}" \
        --Q "${Q}" \
        --TopL "${TOPL}" \
        --Ca "${CA}"
    done
  done
fi

# ============================================================
# 3. Train Trajectory PriorityPowerGNN
# ============================================================
if [ "${DO_TRAIN_PRIORITY_POWER}" -eq 1 ]; then
  echo ""
  echo "============================================================"
  echo "Step 3: Train Trajectory PriorityPowerGNN"
  echo "============================================================"

  set_gpu_for_training_if_needed

  for U in "${U_LIST[@]}"
  do
    TRAIN_PREFIX="${LABELED_DIR}/b1_traj_U${U}_train_N$((TRAIN_DROPS*T))_T${T}"
    STATS_FROM="${TRAIN_PREFIX}.part000.npz"
    OUT_MODEL="${MODEL_DIR}/fl_traj_U${U}_priority_power_iid_N$((TRAIN_DROPS*T))_T${T}_C${CLIENTS}_R${ROUNDS}.pth"

    check_part_files_exist "${TRAIN_PREFIX}"

    if [ ! -f "${STATS_FROM}" ]; then
      echo "[ERROR] Missing stats file: ${STATS_FROM}"
      exit 1
    fi

    if [ -f "${OUT_MODEL}" ]; then
      echo ""
      echo "[Skip] PriorityPowerGNN model exists for U=${U}: ${OUT_MODEL}"
      continue
    fi

    echo ""
    echo "========== Train PriorityPowerGNN | U=${U} =========="

    PYTHONPATH=. python -u scripts/trainers/train_fl_traj_priority_power.py \
      --train_prefix "${TRAIN_PREFIX}" \
      --stats_from "${STATS_FROM}" \
      --out "${OUT_MODEL}" \
      --split_mode iid \
      --num_clients "${CLIENTS}" \
      --rounds "${ROUNDS}" \
      --clients_per_round "${CLIENTS_PER_ROUND}" \
      --local_epochs "${LOCAL_EPOCHS}" \
      --batch_size "${BATCH_SIZE}" \
      --topL_edges "${TOPL}"
  done
fi

# ============================================================
# 4. Optional: Train Trajectory PriorityGNN
# ============================================================
if [ "${DO_TRAIN_PRIORITY}" -eq 1 ]; then
  echo ""
  echo "============================================================"
  echo "Step 4: Train Trajectory PriorityGNN"
  echo "============================================================"

  set_gpu_for_training_if_needed

  for U in "${U_LIST[@]}"
  do
    TRAIN_PREFIX="${LABELED_DIR}/b1_traj_U${U}_train_N$((TRAIN_DROPS*T))_T${T}"
    STATS_FROM="${TRAIN_PREFIX}.part000.npz"
    OUT_MODEL="${MODEL_DIR}/fl_traj_U${U}_priority_iid_N$((TRAIN_DROPS*T))_T${T}_C${CLIENTS}_R${ROUNDS}.pth"

    check_part_files_exist "${TRAIN_PREFIX}"

    if [ ! -f "${STATS_FROM}" ]; then
      echo "[ERROR] Missing stats file: ${STATS_FROM}"
      exit 1
    fi

    if [ -f "${OUT_MODEL}" ]; then
      echo ""
      echo "[Skip] PriorityGNN model exists for U=${U}: ${OUT_MODEL}"
      continue
    fi

    echo ""
    echo "========== Train PriorityGNN | U=${U} =========="

    PYTHONPATH=. python -u scripts/trainers/train_fl_traj_priority.py \
      --train_prefix "${TRAIN_PREFIX}" \
      --stats_from "${STATS_FROM}" \
      --out "${OUT_MODEL}" \
      --split_mode iid \
      --num_clients "${CLIENTS}" \
      --rounds "${ROUNDS}" \
      --clients_per_round "${CLIENTS_PER_ROUND}" \
      --local_epochs "${LOCAL_EPOCHS}" \
      --batch_size "${BATCH_SIZE}" \
      --topL_edges "${TOPL}"
  done
fi

# ============================================================
# 5. Evaluate trajectory UE sweep
# ============================================================
if [ "${DO_EVAL_PRIORITY_POWER}" -eq 1 ] || [ "${DO_EVAL_PRIORITY}" -eq 1 ]; then
  echo ""
  echo "============================================================"
  echo "Step 5: Evaluate Trajectory UE Sweep"
  echo "============================================================"

  set_gpu_for_training_if_needed

  OUT_CSV="${RESULT_DIR}/eval_traj_sweep.csv"
  rm -f "${OUT_CSV}"

  for U in "${U_LIST[@]}"
  do
    TRAIN_PREFIX="${LABELED_DIR}/b1_traj_U${U}_train_N$((TRAIN_DROPS*T))_T${T}"
    TEST_PREFIX="${LABELED_DIR}/b1_traj_U${U}_test_N$((TEST_DROPS*T))_T${T}"
    STATS_FROM="${TRAIN_PREFIX}.part000.npz"

    check_part_files_exist "${TRAIN_PREFIX}"
    check_part_files_exist "${TEST_PREFIX}"

    if [ ! -f "${STATS_FROM}" ]; then
      echo "[ERROR] Missing stats file: ${STATS_FROM}"
      exit 1
    fi

    if [ "${DO_EVAL_PRIORITY_POWER}" -eq 1 ]; then
      MODEL_PATH="${MODEL_DIR}/fl_traj_U${U}_priority_power_iid_N$((TRAIN_DROPS*T))_T${T}_C${CLIENTS}_R${ROUNDS}.pth"

      if [ ! -f "${MODEL_PATH}" ]; then
        echo "[Warning] Missing PriorityPowerGNN model for U=${U}, skip eval:"
        echo "          ${MODEL_PATH}"
      else
        echo ""
        echo "========== Eval PriorityPowerGNN | U=${U} =========="

        PYTHONPATH=. python -u scripts/eval/evaluate_gnn_fl.py \
          --dataset_name "traj_U${U}" \
          --model_name "Traj-U${U}-PriorityPowerGNN-IID" \
          --model_type priority_power \
          --split_mode iid \
          --model_path "${MODEL_PATH}" \
          --test_data "${TEST_PREFIX}" \
          --stats_from "${STATS_FROM}" \
          --out_csv "${OUT_CSV}" \
          --sr_power_mode pred \
          --K "${K}" \
          --Q "${Q}" \
          --TopL "${TOPL}" \
          --Ca "${CA}"
      fi
    fi

    if [ "${DO_EVAL_PRIORITY}" -eq 1 ]; then
      MODEL_PATH="${MODEL_DIR}/fl_traj_U${U}_priority_iid_N$((TRAIN_DROPS*T))_T${T}_C${CLIENTS}_R${ROUNDS}.pth"

      if [ ! -f "${MODEL_PATH}" ]; then
        echo "[Warning] Missing PriorityGNN model for U=${U}, skip eval:"
        echo "          ${MODEL_PATH}"
      else
        echo ""
        echo "========== Eval PriorityGNN | U=${U} =========="

        PYTHONPATH=. python -u scripts/eval/evaluate_gnn_fl.py \
          --dataset_name "traj_U${U}" \
          --model_name "Traj-U${U}-PriorityGNN-IID" \
          --model_type priority \
          --split_mode iid \
          --model_path "${MODEL_PATH}" \
          --test_data "${TEST_PREFIX}" \
          --stats_from "${STATS_FROM}" \
          --out_csv "${OUT_CSV}" \
          --sr_power_mode wmmse \
          --K "${K}" \
          --Q "${Q}" \
          --TopL "${TOPL}" \
          --Ca "${CA}"
      fi
    fi
  done
fi

# ============================================================
# 6. Plot UE sweep comparison figures
# ============================================================
if [ "${DO_PLOT}" -eq 1 ]; then
  echo ""
  echo "============================================================"
  echo "Step 6: Plot UE Sweep Comparison Figures"
  echo "============================================================"

  if [ ! -f "${RESULT_DIR}/eval_traj_sweep.csv" ]; then
    echo "[ERROR] Missing evaluation CSV:"
    echo "        ${RESULT_DIR}/eval_traj_sweep.csv"
    echo "        Please run evaluation first."
    exit 1
  fi

  if [ -f "${STATIC_SWEEP_CSV}" ]; then
    echo ">>> Static sweep CSV found. Plotting Static + Trajectory comparison."

    PYTHONPATH=. python -u scripts/eval/plot_ue_sweep_compare.py \
      --static_csv "${STATIC_SWEEP_CSV}" \
      --traj_csv "${RESULT_DIR}/eval_traj_sweep.csv" \
      --out_dir "${FIG_DIR}" \
      --K "${K}" \
      --Q "${Q}"
  else
    echo "[Warning] Static sweep CSV not found:"
    echo "          ${STATIC_SWEEP_CSV}"
    echo "          Plotting trajectory-only comparison."

    PYTHONPATH=. python -u scripts/eval/plot_ue_sweep_compare.py \
      --traj_csv "${RESULT_DIR}/eval_traj_sweep.csv" \
      --out_dir "${FIG_DIR}" \
      --K "${K}" \
      --Q "${Q}"
  fi
fi

echo ""
echo "============================================================"
echo "Trajectory UE Sweep Finished"
echo "Raw data      : ${RAW_DIR}"
echo "Labeled data  : ${LABELED_DIR}"
echo "Models        : ${MODEL_DIR}"
echo "Evaluation CSV: ${RESULT_DIR}/eval_traj_sweep.csv"
echo "Figures       : ${FIG_DIR}"
echo "============================================================"