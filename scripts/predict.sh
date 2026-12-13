#!/bin/bash
# Predict the held-out slabs with trained models from a terminal.
#
# Usage:
#   bash scripts/predict.sh main D100 D050 D025 D010 D005
#   bash scripts/predict.sh ablation D100
#
# Each slab is predicted together with its two 16-slice gaps (heldout_test_context).
# The notebook later cuts the slab back out and scores it.
# Output: $WORK_DIR/predictions/<experiment>_<density>/. Paths come from the .env file.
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

declare -A DATASET=([D100]=101 [D050]=102 [D025]=103 [D010]=104 [D005]=105)
declare -A TRAINER=([main]=nnUNetTrainer_NoLRMirror_500epochs [ablation]=nnUNetTrainer_NoLRMirror_ExtraAug_500epochs)

EXPERIMENT="$1"
shift || true
if [ -z "$EXPERIMENT" ] || [ -z "${TRAINER[$EXPERIMENT]}" ] || [ $# -eq 0 ]
then
    echo "Usage: bash scripts/predict.sh <main|ablation> <D100|D050|D025|D010|D005> ..."
    exit 1
fi

for DENSITY in "$@"
do
    if [ -z "${DATASET[$DENSITY]}" ]
    then
        echo "Unknown density: $DENSITY. Use D100, D050, D025, D010 or D005."
        exit 1
    fi
    echo "$(date '+%F %T') predict $EXPERIMENT $DENSITY"
    nnUNetv2_predict -i "$nnUNet_raw/heldout_test_context/imagesTs" \
        -o "$WORK_DIR/predictions/${EXPERIMENT}_${DENSITY}" \
        -d "${DATASET[$DENSITY]}" -c 3d_fullres -f all -tr "${TRAINER[$EXPERIMENT]}" -npp 2 -nps 2
done
echo "$(date '+%F %T') done"
