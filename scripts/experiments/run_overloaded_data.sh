#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Static UE Sweep / Overloaded Setting Data Generation
# U = 20, 40, 60, 80
# K = 20, Q = 2, K*Q = 40
# ============================================================

export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=-1

# ----------------------------
# Experiment settings
# ----------------------------
U_LIST=(20 40 60 80)

TRAIN_DROPS=3000
TEST_DROPS=1000

TRAIN_SEED=1234
TEST_SEED=9999

N_AP=64
M=4

K=20
Q=2
TOPL=8
CA=16

# ----------------------------
# Paths
# ----------------------------
BASE_DIR="./cf_data/overload/base"
LABELED_DIR="./cf_data/overload/labeled"

mkdir -p "${BASE_DIR}"
mkdir -p "${LABELED_DIR}"

# ----------------------------
# Check scripts
# ----------------------------
if [ ! -f "scripts/experiments/generate_base_custom.py" ]; then
  echo "[ERROR] Missing scripts/experiments/generate_base_custom.py"
  exit 1
fi

if [ ! -f "scripts/experiments/label_teacher_b1_custom.py" ]; then
  echo "[ERROR] Missing scripts/experiments/label_teacher_b1_custom.py"
  exit 1
fi

# ============================================================
# Main loop
# ============================================================

for U in "${U_LIST[@]}"
do
  echo ""
  echo "============================================================"
  echo "Static UE Sweep | U=${U}"
  echo "K=${K}, Q=${Q}, K*Q=$((K*Q))"
  echo "============================================================"

  TRAIN_BASE="${BASE_DIR}/base_U${U}_train_N${TRAIN_DROPS}_seed${TRAIN_SEED}.npz"
  TEST_BASE="${BASE_DIR}/base_U${U}_test_N${TEST_DROPS}_seed${TEST_SEED}.npz"

  TRAIN_LABEL="${LABELED_DIR}/b1_U${U}_train_N${TRAIN_DROPS}_seed${TRAIN_SEED}.npz"
  TEST_LABEL="${LABELED_DIR}/b1_U${U}_test_N${TEST_DROPS}_seed${TEST_SEED}.npz"

  # ------------------------------------------------------------
  # Generate train base
  # ------------------------------------------------------------
  if [ -f "${TRAIN_BASE}" ]; then
    echo "[Skip] Train base exists: ${TRAIN_BASE}"
  else
    echo "========== Generate U=${U} train =========="

    python -u scripts/experiments/generate_base_custom.py \
      --out "${TRAIN_BASE}" \
      --drops "${TRAIN_DROPS}" \
      --seed "${TRAIN_SEED}" \
      --n_ue "${U}" \
      --n_ap "${N_AP}" \
      --M "${M}" \
      --K "${K}" \
      --Q "${Q}" \
      --TopL "${TOPL}" \
      --Ca "${CA}"
  fi

  # ------------------------------------------------------------
  # Generate test base
  # ------------------------------------------------------------
  if [ -f "${TEST_BASE}" ]; then
    echo "[Skip] Test base exists: ${TEST_BASE}"
  else
    echo "========== Generate U=${U} test =========="

    python -u scripts/experiments/generate_base_custom.py \
      --out "${TEST_BASE}" \
      --drops "${TEST_DROPS}" \
      --seed "${TEST_SEED}" \
      --n_ue "${U}" \
      --n_ap "${N_AP}" \
      --M "${M}" \
      --K "${K}" \
      --Q "${Q}" \
      --TopL "${TOPL}" \
      --Ca "${CA}"
  fi

  # ------------------------------------------------------------
  # Label train
  # ------------------------------------------------------------
  if [ -f "${TRAIN_LABEL}" ]; then
    echo "[Skip] Train label exists: ${TRAIN_LABEL}"
  else
    echo "========== Label U=${U} train =========="

    python -u scripts/experiments/label_teacher_b1_custom.py \
      --base_npz "${TRAIN_BASE}" \
      --out_npz "${TRAIN_LABEL}" \
      --seed "${TRAIN_SEED}" \
      --n_ue "${U}" \
      --n_ap "${N_AP}" \
      --M "${M}" \
      --K "${K}" \
      --Q "${Q}" \
      --TopL "${TOPL}" \
      --Ca "${CA}"
  fi

  # ------------------------------------------------------------
  # Label test
  # ------------------------------------------------------------
  if [ -f "${TEST_LABEL}" ]; then
    echo "[Skip] Test label exists: ${TEST_LABEL}"
  else
    echo "========== Label U=${U} test =========="

    python -u scripts/experiments/label_teacher_b1_custom.py \
      --base_npz "${TEST_BASE}" \
      --out_npz "${TEST_LABEL}" \
      --seed "${TEST_SEED}" \
      --n_ue "${U}" \
      --n_ap "${N_AP}" \
      --M "${M}" \
      --K "${K}" \
      --Q "${Q}" \
      --TopL "${TOPL}" \
      --Ca "${CA}"
  fi

done

echo ""
echo "============================================================"
echo "Static UE sweep data generation + labeling finished."
echo "Base data   : ${BASE_DIR}"
echo "Labeled data: ${LABELED_DIR}"
echo "============================================================"