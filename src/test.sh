#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --job-name=Aug
#SBATCH -w boromir
nvidia-smi
export NCCL_P2P_DISABLE=1

export HOST_NODE_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
torchrun --rdzv-backend=c10d --rdzv-endpoint=$HOST_NODE_ADDR:0 --nproc_per_node=1 \
    test.py     \
    --saved_fn 'E2E_Reg200_(6)'   \
    --num_frames 100  \
    --batch_size 16 \
    --print_freq 100 \
    --dataset_choice 'tennis' \
    --model_choice 'E2E'  \
    --model_config 'configs/model_configs/e2e_200.json' \
    --pretrained_path '../checkpoints/E2E_Reg200_(6)/E2E_Reg200_(6)_best.pth' \


# torchrun --rdzv-endpoint=$HOST_NODE_ADDR:29501 --nproc_per_node=1 plot_embeddings.py