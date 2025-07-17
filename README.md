# MSAGSM

This is the official GitHub repository for the implementation of the **Multi-Scale Attention Gate Shift Module (MSAGSM)** and the **Table Tennis Australia (TTA)** dataset.

---

## 📋 Environment Setup

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)  
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-orange)

We recommend using a virtual environment.  
A sample `environment.yml` (for Conda) is provided for reference.  
You can either use it directly or set up the environment manually based on your system.

```bash
# Example (if using conda):
conda env create -f environment.yml
conda activate msagsm
```

## 📂 Dataset Preparation

A total of **four datasets** are used in this repository.  

For dataset construction — including frame extraction, file renaming, and data loaders — please refer to the official E2E implementation:  

👉 [https://github.com/jhong93/spot](https://github.com/jhong93/spot)

### 🏓 Table Tennis Australia Dataset

To access the **TTA Dataset**, which will be available with the camera ready version please email us directly as this is strictly research only.
We will send you a form to complete.  
Once the signed form is received, we will share the dataset with you.  

> **Note:**  
> This dataset is for research purposes only and cannot be used for any commercial or other non-research activities.

---

## 🧪 Implementation of the MSAGSM

The implementation of **MSAGSM** is located in the following folder:

```text
<src/e2e/impl/gsm.py>
```

## 🚀 Basic Usage

Below are some example commands to help you get started with running the MSAGSM implementation.

### 1️⃣ Clone the repository and set up the environment

```bash
git clone https://github.com/yourname/MSAGSM.git
cd MSAGSM

# (Optional) create and activate conda environment
conda env create -f environment.yml
conda activate msagsm
```

### 🚀 Training and Evaluation

To train a model, use the provided `train_e2e.sh` script as a reference.  
For simplicity, the testing and evaluation commands are also included below.  

Before training:
✅ Ensure you have prepared the dataset.  
✅ Choose the dataset you want to train on.  
✅ Specify the frame directory and the folder name for your training logs.  
✅ Choose a model architecture: `own_e2e`, `tdeed`, or `uglf`.

The MSAGSM configuration files are located in the `configs/model_configs/` folder.  
You can create a new configuration file with your preferred hyperparameters or use one of the existing ones.

---

### 📝 Example Commands

```bash
# Configuration
MODEL_CONFIG="configs/model_configs/e2e_200_hagsm.json"
DATASET="tennis"  # Options: 'tennis', 'finediving', 'fs_comp', 'tta_event'
FOLDER_NAME="E2E_REG200_HAGSM_Tennis"  # Folder name for logs
FRAME_DIR="../data/tennis/frames"
SAVE_DIR="../logs/$FOLDER_NAME"
MODEL_CHOICE="own_e2e"  # Options: 'own_e2e', 'tdeed', 'uglf'

# Training
torchrun --nproc_per_node=1 --rdzv-endpoint=$HOST_NODE_ADDR:0 train_e2e.py \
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
    --save_dir "$SAVE_DIR"

# Testing
torchrun --nproc_per_node=1 --rdzv-endpoint=$HOST_NODE_ADDR:0 test_e2e.py \
    "$SAVE_DIR" \
    "$FRAME_DIR" \
    --model_choice $MODEL_CHOICE \
    --dataset $DATASET \
    -s 'test' \
    --save_as "../results/$FOLDER_NAME" \
    --model_config "$SAVE_DIR/model_config.json"

# Evaluation on high recall
echo "Evaluating on high recall..."
python eval.py -d $DATASET -s test "../results/$FOLDER_NAME.recall.json.gz"

# Evaluation on single class
echo "Evaluating on single class..."
python eval.py -d $DATASET -s test "../results/$FOLDER_NAME.json"
```

### 🗄️ Checkpoints

All pretrained and trained checkpoints can be found at the following link:

👉 [Checkpoints](https://anonymous.4open.science/r/MSAGSM_Checkpoints-AEF0/)

Please download the desired checkpoint files from the folder above.

To evaluate using the pretrained checkpoints, please refer to the provided test_checkpoints.sh script within the repository.
