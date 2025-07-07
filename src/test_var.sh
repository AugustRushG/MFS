#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --job-name=Aug_var
##SBATCH -w legolas
nvidia-smi
export NCCL_P2P_DISABLE=1
export HOST_NODE_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)


torchrun --nproc_per_node=1 --rdzv-endpoint=$HOST_NODE_ADDR:0 test_var.py     \
    --dataset something-v2 \
    --model_config_file './configs/var_model_configs/resnet50_gsf.json' \
    --checkpoint_path '../var_logs/something-v2/resnet_gsf/best.pth.tar' \
