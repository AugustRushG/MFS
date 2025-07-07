#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --job-name=HGSM
#SBATCH -w boromir

nvidia-smi
export NCCL_P2P_DISABLE=1
lscpu | grep "^CPU(s):"
export OMP_NUM_THREADS=1

export HOST_NODE_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
torchrun \
    --rdzv-backend=c10d \
    --rdzv-endpoint=$HOST_NODE_ADDR:0 \
    --nproc_per_node=1 \
    train.py     \
    --num_epochs 50   \
    --val_start_epoch 3 \
    --saved_fn 'E2E_Reg200_(DHGSM)(2)'   \
    --num_frames_clip 100 \
    --mixup \
    --lr 1e-3 \
    --loss_function PCE \
    --optimizer_type adamw  \
    --lr_type plateau \
    --batch_size 16 \
    --print_freq 100 \
    --dataset_choice 'tennis' \
    --model_choice 'E2E'  \
    --model_config 'configs/model_configs/e2e_200_deephgsm.json' \
    --distributed \
    # --num_samples 1000\

# torchrun --nproc_per_node=2 train.py     \
#     --num_epochs 50   \
#     --val_start_epoch 3 \
#     --warm_up_epoch 3 \
#     --saved_fn 'E2E_REG800_RGB_CBAM'   \
#     --num_frames 100  \
#     --mixup \
#     --lr 1e-3 \
#     --optimizer_type adamw  \
#     --lr_type cosin \
#     --batch_size 16 \
#     --print_freq 100 \
#     --dist_url 'env://' \
#     --dist_backend 'nccl' \
#     --multiprocessing_distributed \
#     --distributed \
#     --dataset_choice 'tennis' \
#     --model_choice 'E2E'  \
#     --no_test   \