#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --job-name=Aug_e2e
#SBATCH -w boromir

python -c "import torch; print(torch.version.cuda)"

nvidia-smi
export NCCL_P2P_DISABLE=1
export HOST_NODE_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)


DATASET="tta_event"  # 'tennis', 'finediving', 'fs_comp', 'tta_event'
FOLDER_NAME="e2e_200_tta_hagsm"  # Name for the log folder
FRAME_DIR="/home/s224705071/github/AS_PED/data/tta_event/frames"
SAVE_DIR="../checkpoints/$FOLDER_NAME"
MODEL_CHOICE="own_e2e" # 'own_e2e', 'tdeed', 'uglf'



torchrun --nproc_per_node=1 --rdzv-endpoint=$HOST_NODE_ADDR:0 test_e2e.py     \
    "$SAVE_DIR" \
    "$FRAME_DIR" \
    --model_choice $MODEL_CHOICE \
    --dataset $DATASET \
    -s 'test' \
    --save_as "../results/$FOLDER_NAME" \
    --model_config "$SAVE_DIR/model_config.json" \
    --checkpoint_path "$SAVE_DIR/checkpoint.pth.tar"


# Evaluation on high recall
echo "Evaluating on high recall..."
python eval.py -d $DATASET -s test "../results/$FOLDER_NAME.recall.json.gz"

# Evaluation on single class
echo "Evaluating on single class..."
python eval.py -d $DATASET -s test "../results/$FOLDER_NAME.json"

