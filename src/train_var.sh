#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --job-name=Aug_var
#SBATCH -w boromir
nvidia-smi
export NCCL_P2P_DISABLE=1
export HOST_NODE_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)

# ==== Common Variables ====
DATASET="something-v2"
CONFIG_FILE="./configs/var_model_configs/resnet50_hagsm_[1,3,5]_at2.json"
SAVE_DIR="resnet_hagsm_[1,3,5]_at2_16segments_60epochs"
CHECKPOINT="../var_logs/${DATASET}/${SAVE_DIR}/best.pth.tar"

torchrun --nproc_per_node=1 --rdzv-endpoint=$HOST_NODE_ADDR:0 train_var.py     \
    --dataset $DATASET \
    --split training \
    --model_config_file $CONFIG_FILE \
    --save_dir $SAVE_DIR \
    --batch_size 32 \
    --num_segments 16 \
    --num_epochs 60 \
    --lr 0.0001 \
    --warm_up_epochs 3 \


torchrun --nproc_per_node=1 --rdzv-endpoint=$HOST_NODE_ADDR:0 test_var.py     \
    --dataset $DATASET \
    --model_config_file $CONFIG_FILE \
    --checkpoint_path $CHECKPOINT \

