#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --job-name=Aug_e2e
# #SBATCH -w boromir

python -c "import torch; print(torch.version.cuda)"

nvidia-smi
export NCCL_P2P_DISABLE=1
export HOST_NODE_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)


MODEL_CONFIG="configs/model_configs/e2e_200_hagsm_[1]_at2.json"
DATASET="tta_event"  # 'tennis', 'finediving', 'fs_comp', 'tta_event'
FOLDER_NAME="E2E_REG200_HAGSM_[1]_AT2_TTA_clip25"  # Name for the log folder
FRAME_DIR="../data/tta_event/frames"
SAVE_DIR="../logs/$FOLDER_NAME"
MODEL_CHOICE="own_e2e" # 'own_e2e', 'tdeed', 'uglf'


# Training
torchrun --nproc_per_node=1 --rdzv-endpoint=$HOST_NODE_ADDR:0 train_e2e.py     \
    --dataset $DATASET \
    --frame_dir $FRAME_DIR \
    --modality 'rgb' \
    --feature_arch $MODEL_CHOICE \
    --temporal_arch $MODEL_CHOICE \
    --batch_size 8 \
    --clip_len 25 \
    --num_epochs 50 \
    --start_val_epoch 30 \
    --model_config $MODEL_CONFIG \
    --save_dir "../logs/$FOLDER_NAME" \
    # --learning_rate 1e-4 \

# Testing
torchrun --nproc_per_node=1 --rdzv-endpoint=$HOST_NODE_ADDR:0 test_e2e.py     \
    "../logs/$FOLDER_NAME" \
    "$FRAME_DIR" \
    --model_choice $MODEL_CHOICE \
    --dataset $DATASET \
    -s 'test' \
    --save_as "../results/$FOLDER_NAME" \
    --model_config "$SAVE_DIR/model_config.json" \

# Evaluation on high recall
echo "Evaluating on high recall..."
python eval.py -d $DATASET -s test "../results/$FOLDER_NAME.recall.json.gz"

# Evaluation on single class
echo "Evaluating on single class..."
python eval.py -d $DATASET -s test "../results/$FOLDER_NAME.json"

##### Offical model testing, just need the model config folder path 
# torchrun --nproc_per_node=1 --rdzv-endpoint=$HOST_NODE_ADDR:29510 test_e2e.py     \ 
#     '/home/s224705071/github/AS_PED/logs/official_E2E_Reg800' \
#     '/home/s224705071/github/AS_PED/data/tennis/frames' \
#     --dataset 'tennis' \
#     -s 'test' \
#     --save_as '/home/s224705071/github/AS_PED/results/official_E2E_Reg800'