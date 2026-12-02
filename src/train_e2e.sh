#!/bin/bash
# Train a model, then run inference and evaluation on the test split.
# Run from src/. Any variable below can be overridden from the environment:
#   DATASET=finediving DATA_DIR=/path/to/finediving bash train_e2e.sh
set -euo pipefail

DATASET="${DATASET:-tennis}"            # tennis, finediving, fs_comp, fs_perf, tta_event
DATA_DIR="${DATA_DIR:-../data/$DATASET}"  # class.txt, {train,val,test}.json and frames/
FRAME_DIR="${FRAME_DIR:-$DATA_DIR/frames}"
MODEL_CHOICE="${MODEL_CHOICE:-own_e2e}" # own_e2e, uglf
MODEL_CONFIG="${MODEL_CONFIG:-configs/model_configs/e2e_200_mfs_[1,2,3]_at2.json}"
RUN_NAME="${RUN_NAME:-e2e_200_mfs_$DATASET}"
SAVE_DIR="${SAVE_DIR:-../logs/$RUN_NAME}"
PRED="../results/$RUN_NAME"

python train_e2e.py \
    --dataset "$DATASET" \
    --frame_dir "$FRAME_DIR" \
    --label_dir "$DATA_DIR" \
    --model_choice "$MODEL_CHOICE" \
    --model_config "$MODEL_CONFIG" \
    --batch_size 16 \
    --clip_len 100 \
    --num_epochs 50 \
    --start_val_epoch 10 \
    --save_dir "$SAVE_DIR"

python test_e2e.py "$SAVE_DIR" "$FRAME_DIR" \
    --model_choice "$MODEL_CHOICE" \
    --dataset "$DATASET" \
    --label_dir "$DATA_DIR" \
    --split test \
    --save_as "$PRED"

echo "Evaluating high-recall predictions..."
python eval.py "$PRED.recall.json.gz" -d "$DATASET" --label_dir "$DATA_DIR" -s test

echo "Evaluating single-class predictions..."
python eval.py "$PRED.json" -d "$DATASET" --label_dir "$DATA_DIR" -s test
