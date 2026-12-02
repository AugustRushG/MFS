# MFS: Multi-Focus Temporal Shifting

Code for the paper [Multi-Focus Temporal Shifting for Precise Event Spotting in Sports Videos](https://arxiv.org/abs/2507.07381).

Official implementation of **Multi-Focus Temporal Shifting (MFS)** for precise event spotting in sports video, and home of the **Table Tennis Australia (TTA)** dataset.

MFS is a plug-in module for 2D CNN backbones. It applies multi-head spatial attention to a subset of feature channels, then runs gated temporal shifts at several dilations and fuses them with learned weights. It is selected with `"temporal_shift_mode": "mfs"` in the configs and implemented in [src/e2e/impl/mfs.py](src/e2e/impl/mfs.py).

## Installation

```bash
git clone https://github.com/AugustRushG/MSAGSM.git
cd MSAGSM
conda env create -f environment.yml
conda activate mfs
```

The environment uses Python 3.11 and PyTorch 2.6 with CUDA 12.4. Training and inference need a CUDA GPU. ImageNet weights for the backbone are downloaded the first time a model is built.

## Data

Each dataset is a folder of labels and extracted frames:

```text
data/
└── tennis/
    ├── class.txt        # one class name per line
    ├── train.json
    ├── val.json
    ├── test.json
    └── frames/
        └── <video>/000000.jpg, 000001.jpg, ...
```

Frames are numbered from 0 with six digits. Each label file is a list of videos:

```json
[{"video": "<video>", "num_frames": 300, "fps": 25.0, "num_events": 1,
  "events": [{"frame": 42, "label": "<class>"}]}]
```

| Dataset | `--dataset` | Source |
|---|---|---|
| Tennis | `tennis` | [E2E-Spot](https://github.com/jhong93/spot) |
| FineDiving | `finediving` | [E2E-Spot](https://github.com/jhong93/spot) |
| Figure Skating | `fs_comp`, `fs_perf` | [E2E-Spot](https://github.com/jhong93/spot) |
| Table Tennis Australia | `tta_event` | On request, see below |

Follow E2E-Spot for videos and labels. These scripts, run from `src/`, prepare the frames:

```bash
# Tennis or figure skating ("tennis" or "fs"); labels must already be in ../data
python frames_as_jpg.py tennis /path/to/videos -o ../data/tennis/frames

# FineDiving
python copy_frames_finediving.py /path/to/original/frames ../data/finediving/frames
```

### TTA dataset

The TTA dataset is available on request for **research use only**; commercial use is not permitted. Please contact the authors to obtain the request form. The dataset is shared once the signed form is received.

## Usage

Run all commands from `src/`.

### Train, test and evaluate

```bash
bash train_e2e.sh
```

The script trains a model, predicts on the test split and reports mAP. Override its settings through environment variables:

```bash
DATASET=finediving \
DATA_DIR=/path/to/finediving \
MODEL_CHOICE=uglf \
MODEL_CONFIG=configs/model_configs/uglf_mfs_[1,2,3]_at2.json \
RUN_NAME=uglf_mfs_finediving \
bash train_e2e.sh
```

To run the steps separately:

```bash
python train_e2e.py \
    --dataset tennis \
    --frame_dir ../data/tennis/frames \
    --model_choice own_e2e \
    --model_config configs/model_configs/e2e_200_mfs.json \
    --batch_size 16 --clip_len 100 --num_epochs 50 --start_val_epoch 10 \
    --save_dir ../logs/e2e_200_mfs_tennis

python test_e2e.py ../logs/e2e_200_mfs_tennis ../data/tennis/frames \
    --model_choice own_e2e -s test --save_as ../results/e2e_200_mfs_tennis

python eval.py ../results/e2e_200_mfs_tennis.recall.json.gz -d tennis -s test
```

Labels are read from `../data/<dataset>` unless `--label_dir` is given. Add `--resume` to continue an interrupted training run, and `--profile` to `test_e2e.py` to report MACs and parameters.

`test_e2e.py` writes three files: `.recall.json.gz` (all predictions with score at least 0.01, used for mAP), `.json` (the top class per frame) and `.score.json.gz` (raw scores). `eval.py` reports mAP at tolerances of 0, 1, 2 and 4 frames, with and without non-maximum suppression.

## Models and configs

| `--model_choice` | Architecture | Configs in `src/configs/model_configs/` |
|---|---|---|
| `own_e2e` | E2E-Spot | `e2e_*.json` |
| `uglf` | UGLF | `uglf_*.json` |

Main config fields:

| Field | Meaning |
|---|---|
| `base_model` | Backbone, e.g. `regnety_002` or `resnet18` |
| `temporal_shift_mode` | `mfs` (ours), `gsm`, `gsf`, `hgsm`, `hgsf` or `tsm` |
| `dilations` | Temporal dilations for the multi-scale modules, e.g. `[1, 2, 3]` |
| `num_heads` | Number of spatial attention heads for `mfs` |

`num_classes` and `num_frames_clip` are set from the dataset and `--clip_len` when training. In config names, `[1,2,3]` lists the dilations and `at2` gives the number of heads.

## Repository structure

```text
src/
├── train_e2e.py, test_e2e.py, eval.py      # entry points
├── train_e2e.sh                           # end-to-end script
├── frames_as_jpg.py                        # frame preparation
├── copy_frames_finediving.py
├── configs/model_configs/                  # model configs
└── e2e/
    ├── impl/                               # MFS (ours), GSM, GSF, TSM, ...
    ├── shift.py                            # inserts shift modules into backbones
    ├── build.py                            # builds a model from a config
    ├── e2e_model.py, uglf_model.py
    └── frame.py, score.py, ...             # data loading and metrics
```

## Acknowledgements

This code builds on [E2E-Spot](https://github.com/jhong93/spot), [UGLF](https://github.com/Fsoft-AIC/UGLF), [GSM](https://github.com/swathikirans/GSM), [GSF](https://github.com/swathikirans/GSF), TSM and ASFormer. License notices are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) and the source file headers.

## Citation

If you use this code or the TTA dataset, please cite:

```bibtex
@misc{xu2025multifocustemporalshiftingprecise,
      title={Multi-Focus Temporal Shifting for Precise Event Spotting in Sports Videos},
      author={Hao Xu and Xinyu Wei and Sam Wells and Sunil Aryal},
      year={2025},
      eprint={2507.07381},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2507.07381},
}
```

## License

This project is released under the [MIT License](LICENSE). Third-party code remains under its original license. The license does not cover the TTA dataset, which is for research use only.
