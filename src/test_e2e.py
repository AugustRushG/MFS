#!/usr/bin/env python3
""" Inference for E2E-Spot """

import os
import argparse
import re
import torch
import json
import numpy as np

from e2e.frame import ActionSpotVideoDataset
from e2e.io import load_json
from e2e.dataset import load_classes
from e2e.e2e_model import E2EModel as OfficialE2EModel, OwnE2EModel
from e2e.tdeed_model import TDEEDModel
from e2e.uglf_model import UGLFModel
from train_e2e import evaluate
from models.e2e import E2EModel
from models.model_utils import make_data_parallel, get_num_parameters, load_pretrained_model
from ptflops import get_model_complexity_info


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('model_dir', help='Path to the model dir')
    parser.add_argument('frame_dir', help='Path to the frame dir')
    parser.add_argument('-s', '--split',
                        choices=['train', 'val', 'test', 'challenge'],
                        required=True)
    parser.add_argument('--no_overlap', action='store_true')

    save = parser.add_mutually_exclusive_group()
    save.add_argument('--save', action='store_true',
                      help='Save predictions with default names')
    save.add_argument('--save_as', help='Save predictions with a custom prefix')

    parser.add_argument('-d', '--dataset',
                        help='Dataset name if not inferrable from the config')
    parser.add_argument('--model_config', type=str, default=None, metavar='PATH',
                        help='path to the json file containing the model configuration')
    parser.add_argument('--checkpoint_path', type=str, default=None, metavar='PATH',)
    parser.add_argument('--model_choice', type=str, default='own_e2e', metavar='PATH',
                        help='model type: e2e or tdeed or uglf')
    return parser.parse_args()


def get_best_epoch(model_dir, key='val_mAP'):
    data = load_json(os.path.join(model_dir, 'loss.json'))
    best = max(data, key=lambda x: x[key])
    return best['epoch']


def get_last_epoch(model_dir):
    regex = re.compile(r'checkpoint_(\d+)\.pt')

    last_epoch = -1
    for file_name in os.listdir(model_dir):
        m = regex.match(file_name)
        if m:
            epoch = int(m.group(1))
            last_epoch = max(last_epoch, epoch)
    assert last_epoch >= 0
    return last_epoch


def official_main(model_dir, frame_dir, split, no_overlap, save, save_as, dataset, model_config=None, model_choice='e2e', checkpoint_path=None):
    config_path = os.path.join(model_dir, 'config.json')
    with open(config_path) as fp:
        print(fp.read())

    config = load_json(config_path)
    if checkpoint_path is not None:
        best_epoch = None
    elif os.path.isfile(os.path.join(model_dir, 'loss.json')):
        best_epoch = get_best_epoch(model_dir)
        print('Best epoch:', best_epoch)
    else:
        best_epoch = get_last_epoch(model_dir)

    if dataset is None:
        dataset = config['dataset']
    else:
        if dataset != config['dataset']:
            print('Dataset mismatch: {} != {}'.format(
                dataset, config['dataset']))

    classes = load_classes(os.path.join('../data', dataset, 'class.txt'))

    if model_config is not None and model_choice == 'own_e2e':
        with open(model_config, 'r') as f:
            model_config = json.load(f)
        model_config['num_classes'] = len(classes) + 1
        model = OwnE2EModel(model_config)
    elif model_choice == 'tdeed' and model_config is not None:
        with open(model_config, 'r') as f:
            model_config = json.load(f)
        model_config['num_classes'] = len(classes)
        model = TDEEDModel(args=model_config)
    elif model_choice == 'uglf':
        with open(model_config, 'r') as f:
            model_config = json.load(f)
        model_config['num_classes'] = len(classes)+1
        model = UGLFModel(model_config)
    else:
        model = OfficialE2EModel(
            len(classes) + 1, config['feature_arch'], config['temporal_arch'],
            clip_len=config['clip_len'], modality=config['modality'],
            multi_gpu=config['gpu_parallel'])
    if checkpoint_path is None:
        print('Loading checkpoint from epoch', best_epoch)
        model.load(torch.load(os.path.join(
            model_dir, 'checkpoint_{:03d}.pt'.format(best_epoch))))
    else:
        print('Loading checkpoint:', checkpoint_path)
        model.load(torch.load(checkpoint_path))

    split_path = os.path.join('../data', dataset, '{}.json'.format(split))
    split_data = ActionSpotVideoDataset(
        classes, split_path, frame_dir, config['modality'], config['clip_len'],
        overlap_len=0 if no_overlap else config['clip_len'] // 2,
        crop_dim=config['crop_dim'])

    pred_file = None
    if save_as is not None:
        pred_file = save_as
    elif save is not None:
        pred_file = os.path.join(
            model_dir, 'pred-{}.{}'.format(split, best_epoch))
        assert not os.path.exists(pred_file), pred_file

    if pred_file is not None:
        print('Saving predictions:', pred_file)

    evaluate(model, split_data, split.upper(), classes, pred_file,
             calc_stats=False, plot_pr=True, save_scores=True,
             high_recall_score_threshold=0.01)
    
    return model


def own_main(checkpoint_path, frame_dir, split, no_overlap, save, save_as, dataset, model_config):
    classes = load_classes(os.path.join('../data', dataset, 'class.txt'))

    with open(model_config, 'r') as f:
            model_config = json.load(f)

    clip_length = model_config['num_frames_clip'] 

    model = E2EModel(model_config)
    gpu_idx = int(os.environ["LOCAL_RANK"])
    device = torch.device(f'cuda:{gpu_idx}')
    model=load_pretrained_model(model, checkpoint_path, gpu_idx) # load the model 
    model.to(device)

    split_path = os.path.join('../data', dataset, '{}.json'.format(split))
    split_data = ActionSpotVideoDataset(
        classes, split_path, frame_dir, 'rgb', clip_length,
        overlap_len=0 if no_overlap else clip_length // 2,
        crop_dim=224)

    pred_file = None
    if save_as is not None:
        pred_file = save_as

    if pred_file is not None:
        print('Saving predictions:', pred_file)

    evaluate(model, split_data, split.upper(), classes, pred_file,
             calc_stats=False)


def load_check(model, checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    state_dict = ckpt.get('state_dict', ckpt)
    inner = model._model
    incompat = inner.load_state_dict(state_dict, strict=False)

    all_model_keys = set(inner.state_dict().keys())
    loaded_keys    = all_model_keys - set(incompat.missing_keys)
    print(f"✅ Loaded {len(loaded_keys)}/{len(all_model_keys)} params")
    print("Missing keys:")
    print("\n".join(incompat.missing_keys))
    print("Unexpected keys in checkpoint:")
    print("\n".join(incompat.unexpected_keys))

    return model

def test_load_model():
    # 1) load the raw checkpoint (might be nested under "state_dict")
    ckpt = torch.load('/home/s224705071/github/AS_PED/logs/official_E2E_Reg800_(HGSM)_(CBAM)/checkpoint_024.pt', map_location='cpu')
    state_dict = ckpt.get('state_dict', ckpt)

    model_config_path = 'configs/model_configs/e2e_800_hgsm.json'
    with open(model_config_path, 'r') as f:
        model_config = json.load(f)
    wrapper = OwnE2EModel(model_config, device='cpu')

    inner = wrapper._model 
    # 4) model.state_dict() is an OrderedDict of all your model’s parameters
    incompat = inner.load_state_dict(state_dict, strict=False)

    # 5) Now inspect
    all_model_keys = set(inner.state_dict().keys())
    loaded_keys    = all_model_keys - set(incompat.missing_keys)
    print(f"✅ Loaded {len(loaded_keys)}/{len(all_model_keys)} params")
    print("Missing keys:")
    print("\n".join(incompat.missing_keys))
    print("Unexpected keys in checkpoint:")
    print("\n".join(incompat.unexpected_keys))

if __name__ == '__main__':
    configs = get_args()
    model = official_main(configs.model_dir, configs.frame_dir, configs.split,
              configs.no_overlap, configs.save, configs.save_as,
              configs.dataset, configs.model_config, configs.model_choice, configs.checkpoint_path)
    # own_main(configs.checkpoint_path, configs.frame_dir, configs.split,
    #           configs.no_overlap, configs.save, configs.save_as,
    #           configs.dataset, configs.model_config)


    # model_config = 'configs/model_configs/e2e_200_hagsm_at3.json'
    # with open(model_config, 'r') as f:
    #     model_config = json.load(f)
    # model_config['num_classes'] = 5
    # model = OwnE2EModel(model_config, device='cpu')
    # # model = TDEEDModel(args=model_config, device='cpu')
    # checkpoint_path = '../logs/official_E2E_Reg200_(HAGSM)_(FineDiving)_[1,2,3]_at1/checkpoint_014.pt'
    # model = load_check(model, checkpoint_path)

    print("Total parameters:", sum(p.numel() for p in model._model.parameters()))

    macs, params = get_model_complexity_info(model._model, (100, 3,224,224), print_per_layer_stat=False, as_strings=True,)
    print(f"MACs: {macs}, Params: {params}")

    alpha_stack = []
    for name, param in model._model.named_parameters():
        if name.endswith(".alpha"):
            alpha_array = param.data.cpu().numpy()  # shape: (6,)
            print(f"{name} →", alpha_array)
            alpha_stack.append(alpha_array)

    if alpha_stack:
        alpha_stack = np.stack(alpha_stack)  # shape: (num_layers, 6)
        position_wise_mean = alpha_stack.mean(axis=0)  # shape: (6,)
        print("Position-wise alpha means:", position_wise_mean)
    else:
        print("No alpha parameters found.")