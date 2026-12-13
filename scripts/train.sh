#!/bin/bash
# Plan, preprocess and train the nnU-Net models from a terminal.
#
# Usage:
#   bash scripts/train.sh preprocess          plan and preprocess the five datasets (run once)
#   bash scripts/train.sh main D100 D050      train the main models for these densities
#   bash scripts/train.sh ablation D025       train the augmentation ablation models
#
# Densities: D100 D050 D025 D010 D005. One model takes about 10-14 hours on one GPU.
# Paths come from the .env file in the repository folder.
set -e
cd "$(dirname "$0")/.."
if [ ! -f .env ]
then
    echo "No .env file. Copy .env.example to .env and set your paths."
    exit 1
fi
set -a
source .env
set +a
WORK_DIR="${WORK_DIR/#\~/$HOME}"
export nnUNet_raw="$WORK_DIR/nnUNet_raw"
export nnUNet_preprocessed="$WORK_DIR/nnUNet_preprocessed"
export nnUNet_results="$WORK_DIR/nnUNet_results"
mkdir -p "$WORK_DIR/logs"

declare -A DATASET=([D100]=101 [D050]=102 [D025]=103 [D010]=104 [D005]=105)
declare -A TRAINER=([main]=nnUNetTrainer_NoLRMirror_500epochs [ablation]=nnUNetTrainer_NoLRMirror_ExtraAug_500epochs)

if [ "$1" = "preprocess" ]
then
    nnUNetv2_plan_and_preprocess -d 101 102 103 104 105 -c 3d_fullres -np "${N_PROC:-2}" --verify_dataset_integrity
    exit 0
fi

EXPERIMENT="$1"
shift || true
if [ -z "$EXPERIMENT" ] || [ -z "${TRAINER[$EXPERIMENT]}" ] || [ $# -eq 0 ]
then
    echo "Usage: bash scripts/train.sh preprocess"
    echo "       bash scripts/train.sh <main|ablation> <D100|D050|D025|D010|D005> ..."
    exit 1
fi

# nnU-Net finds a trainer only inside its own package folder, so copy our trainers there.
TRAINER_DIR=$(python3 - <<'PYTHON'
import os
import nnunetv2
print(os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer", "variants", "data_augmentation"))
PYTHON
)
cp nnunet_trainers/*.py "$TRAINER_DIR/"

for DENSITY in "$@"
do
    if [ -z "${DATASET[$DENSITY]}" ]
    then
        echo "Unknown density: $DENSITY. Use D100, D050, D025, D010 or D005."
        exit 1
    fi
    echo "$(date '+%F %T') train $EXPERIMENT $DENSITY (log: $WORK_DIR/logs/train_${EXPERIMENT}_${DENSITY}.log)"
    nnUNetv2_train "${DATASET[$DENSITY]}" 3d_fullres all -tr "${TRAINER[$EXPERIMENT]}" \
        > "$WORK_DIR/logs/train_${EXPERIMENT}_${DENSITY}.log" 2>&1
done
echo "$(date '+%F %T') done"
