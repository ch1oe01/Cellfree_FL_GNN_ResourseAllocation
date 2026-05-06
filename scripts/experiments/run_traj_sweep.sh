#!/usr/bin/env bash
set -e

# ============================================================
# Trajectory UE Sweep Experiment
# U = 20, 40, 60, 80
# T = 10
# train_drops = 300  -> 3000 graph samples
# test_drops  = 100  -> 1000 graph samples
# ============================================================

export PYTHONPATH=.

# ----------------------------
# Switches
# ----------------------------
DO_GENERATE=1
DO_LABEL=1
DO_TRAIN_PRIORITY_POWER=1
DO_TRAIN_PRIORITY=0
DO_EVAL=1
DO_PLOT=1

# ----------------------------
# Basic experiment settings
# ----------------------------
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

# ----------------------------
# Paths
# ----------------------------
RAW_DIR="./cf_data/traj_sweep/raw"
LABELED_DIR="./cf_data/traj_sweep/labeled"
MODEL_DIR="./cf_data/traj_sweep/models"
RESULT_DIR="./cf_data/traj_sweep/results"
FIG_DIR="./cf_data/traj_sweep/results/figures"

mkdir -p ${RAW_DIR}
mkdir -p ${LABELED_DIR}
mkdir -p ${MODEL_DIR}
mkdir -p ${RESULT_DIR}
mkdir -p ${FIG_DIR}

# ============================================================
# 1. Generate raw trajectory data
# ============================================================

if [ "${DO_GENERATE}" -eq 1 ]; then
  echo "============================================================"
  echo "Step 1: Generate raw trajectory data"
  echo "============================================================"

  # Sionna channel generation 建議用 CPU，避免 GPU JIT 問題
  export CUDA_VISIBLE_DEVICES=-1

  for U in "${U_LIST[@]}"
  do
    echo ""
    echo "========== Generate Traj Raw Data | U=${U} =========="

    python scripts/experiments/generate_traj_custom.py \
      --ofdm center \
      --adj_mode topL \
      --topL ${TOPL} \
      --T ${T} \
      --train_drops ${TRAIN_DROPS} \
      --test_drops ${TEST_DROPS} \
      --chunk ${CHUNK} \
      --train_seed ${TRAIN_SEED} \
      --test_seed ${TEST_SEED} \
      --train_prefix ${RAW_DIR}/traj_U${U}_train_N$((TRAIN_DROPS*T))_T${T} \
      --test_prefix ${RAW_DIR}/traj_U${U}_test_N$((TEST_DROPS*T))_T${T} \
      --n_ue ${U} \
      --n_ap ${N_AP} \
      --M ${M} \
      --K ${K} \
      --Q ${Q} \
      --TopL ${TOPL} \
      --Ca ${CA}
  done
fi


# ============================================================
# 2. Teacher labeling
# ============================================================

if [ "${DO_LABEL}" -eq 1 ]; then
  echo "============================================================"
  echo "Step 2: Teacher labeling"
  echo "============================================================"

  # Labeling 也建議用 CPU
  export CUDA_VISIBLE_DEVICES=-1

  for U in "${U_LIST[@]}"
  do
    TRAIN_PREFIX=${RAW_DIR}/traj_U${U}_train_N$((TRAIN_DROPS*T))_T${T}
    TEST_PREFIX=${RAW_DIR}/traj_U${U}_test_N$((TEST_DROPS*T))_T${T}

    echo ""
    echo "========== Label Traj Train | U=${U} =========="

    for f in ${TRAIN_PREFIX}.part*.npz
    do
      base=$(basename "$f")

      python scripts/experiments/label_teacher_b1_custom.py \
        --base_npz "$f" \
        --out_npz "${LABELED_DIR}/b1_${base}" \
        --seed ${TRAIN_SEED} \
        --n_ue ${U} \
        --n_ap ${N_AP} \
        --M ${M} \
        --K ${K} \
        --Q ${Q} \
        --TopL ${TOPL} \
        --Ca ${CA}
    done

    echo ""
    echo "========== Label Traj Test | U=${U} =========="

    for f in ${TEST_PREFIX}.part*.npz
    do
      base=$(basename "$f")

      python scripts/experiments/label_teacher_b1_custom.py \
        --base_npz "$f" \
        --out_npz "${LABELED_DIR}/b1_${base}" \
        --seed ${TEST_SEED} \
        --n_ue ${U} \
        --n_ap ${N_AP} \
        --M ${M} \
        --K ${K} \
        --Q ${Q} \
        --TopL ${TOPL} \
        --Ca ${CA}
    done
  done
fi


# ============================================================
# 3. Train Trajectory PriorityPowerGNN
# ============================================================

if [ "${DO_TRAIN_PRIORITY_POWER}" -eq 1 ]; then
  echo "============================================================"
  echo "Step 3: Train Trajectory PriorityPowerGNN"
  echo "============================================================"

  # PyTorch GNN training 可以用 GPU，所以取消 CPU 限制
  unset CUDA_VISIBLE_DEVICES

  for U in "${U_LIST[@]}"
  do
    TRAIN_PREFIX=${LABELED_DIR}/b1_traj_U${U}_train_N$((TRAIN_DROPS*T))_T${T}
    STATS_FROM=${TRAIN_PREFIX}.part000.npz
    OUT_MODEL=${MODEL_DIR}/fl_traj_U${U}_priority_power_iid_N$((TRAIN_DROPS*T))_T${T}_C${CLIENTS}_R${ROUNDS}.pth

    echo ""
    echo "========== Train PriorityPowerGNN | U=${U} =========="

    PYTHONPATH=. python scripts/trainers/train_fl_traj_priority_power.py \
      --train_prefix ${TRAIN_PREFIX} \
      --stats_from ${STATS_FROM} \
      --out ${OUT_MODEL} \
      --split_mode iid \
      --num_clients ${CLIENTS} \
      --rounds ${ROUNDS} \
      --clients_per_round ${CLIENTS_PER_ROUND} \
      --local_epochs ${LOCAL_EPOCHS} \
      --batch_size ${BATCH_SIZE} \
      --K ${K} \
      --Q ${Q} \
      --TopL ${TOPL} \
      --Ca ${CA}
  done
fi


# ============================================================
# 4. Optional: Train Trajectory PriorityGNN
# ============================================================

if [ "${DO_TRAIN_PRIORITY}" -eq 1 ]; then
  echo "============================================================"
  echo "Step 4: Train Trajectory PriorityGNN"
  echo "============================================================"

  unset CUDA_VISIBLE_DEVICES

  for U in "${U_LIST[@]}"
  do
    TRAIN_PREFIX=${LABELED_DIR}/b1_traj_U${U}_train_N$((TRAIN_DROPS*T))_T${T}
    STATS_FROM=${TRAIN_PREFIX}.part000.npz
    OUT_MODEL=${MODEL_DIR}/fl_traj_U${U}_priority_iid_N$((TRAIN_DROPS*T))_T${T}_C${CLIENTS}_R${ROUNDS}.pth

    echo ""
    echo "========== Train PriorityGNN | U=${U} =========="

    PYTHONPATH=. python scripts/trainers/train_fl_traj_priority.py \
      --train_prefix ${TRAIN_PREFIX} \
      --stats_from ${STATS_FROM} \
      --out ${OUT_MODEL} \
      --split_mode iid \
      --num_clients ${CLIENTS} \
      --rounds ${ROUNDS} \
      --clients_per_round ${CLIENTS_PER_ROUND} \
      --local_epochs ${LOCAL_EPOCHS} \
      --batch_size ${BATCH_SIZE}
  done
fi


# ============================================================
# 5. Evaluate trajectory UE sweep
# ============================================================

if [ "${DO_EVAL}" -eq 1 ]; then
  echo "============================================================"
  echo "Step 5: Evaluate Trajectory UE Sweep"
  echo "============================================================"

  unset CUDA_VISIBLE_DEVICES

  OUT_CSV=${RESULT_DIR}/eval_traj_sweep.csv
  rm -f ${OUT_CSV}

  for U in "${U_LIST[@]}"
  do
    TRAIN_PREFIX=${LABELED_DIR}/b1_traj_U${U}_train_N$((TRAIN_DROPS*T))_T${T}
    TEST_PREFIX=${LABELED_DIR}/b1_traj_U${U}_test_N$((TEST_DROPS*T))_T${T}
    STATS_FROM=${TRAIN_PREFIX}.part000.npz

    if [ "${DO_TRAIN_PRIORITY_POWER}" -eq 1 ]; then
      echo ""
      echo "========== Eval PriorityPowerGNN | U=${U} =========="

      PYTHONPATH=. python scripts/eval/evaluate_gnn_fl.py \
        --dataset_name traj_U${U} \
        --model_name Traj-U${U}-PriorityPowerGNN-IID \
        --model_type priority_power \
        --split_mode iid \
        --model_path ${MODEL_DIR}/fl_traj_U${U}_priority_power_iid_N$((TRAIN_DROPS*T))_T${T}_C${CLIENTS}_R${ROUNDS}.pth \
        --test_data ${TEST_PREFIX} \
        --stats_from ${STATS_FROM} \
        --out_csv ${OUT_CSV} \
        --sr_power_mode pred \
        --K ${K} \
        --Q ${Q} \
        --TopL ${TOPL} \
        --Ca ${CA}
    fi

    if [ "${DO_TRAIN_PRIORITY}" -eq 1 ]; then
      echo ""
      echo "========== Eval PriorityGNN | U=${U} =========="

      PYTHONPATH=. python scripts/eval/evaluate_gnn_fl.py \
        --dataset_name traj_U${U} \
        --model_name Traj-U${U}-PriorityGNN-IID \
        --model_type priority \
        --split_mode iid \
        --model_path ${MODEL_DIR}/fl_traj_U${U}_priority_iid_N$((TRAIN_DROPS*T))_T${T}_C${CLIENTS}_R${ROUNDS}.pth \
        --test_data ${TEST_PREFIX} \
        --stats_from ${STATS_FROM} \
        --out_csv ${OUT_CSV} \
        --sr_power_mode wmmse \
        --K ${K} \
        --Q ${Q} \
        --TopL ${TOPL} \
        --Ca ${CA}
    fi
  done
fi


# ============================================================
# 6. Plot trajectory UE sweep figures
# ============================================================

if [ "${DO_PLOT}" -eq 1 ]; then
  echo "============================================================"
  echo "Step 6: Plot Trajectory UE Sweep Figures"
  echo "============================================================"

  PYTHONPATH=. python scripts/eval/plot_traj_ue_sweep.py \
    --csv ${RESULT_DIR}/eval_traj_sweep.csv \
    --out_dir ${FIG_DIR}
fi


echo ""
echo "============================================================"
echo "Trajectory UE Sweep Finished"
echo "Results:"
echo "${RESULT_DIR}/eval_traj_sweep.csv"
echo "${FIG_DIR}"
echo "============================================================"