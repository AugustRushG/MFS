#!/usr/bin/env python3
""" Inference for E2E-Spot """

import os
import argparse
import re
import torch

from e2e.build import MODEL_CHOICES, build_model
from e2e.frame import ActionSpotVideoDataset
from e2e.io import load_json
from e2e.dataset import DATASETS, load_classes
from train_e2e import evaluate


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

    parser.add_argument('-d', '--dataset', choices=DATASETS,
                        help='Dataset name if not inferrable from the config')
    parser.add_argument('--label_dir', type=str,
                        help='Dir with class.txt and the json labels '
                             '(default: ../data/<dataset>)')
    parser.add_argument('--model_choice', choices=MODEL_CHOICES,
                        default='own_e2e')
    parser.add_argument('--model_config', type=str, metavar='PATH',
                        help='Path to the JSON model config '
                             '(default: <model_dir>/model_config.json)')
    parser.add_argument('--checkpoint_path', type=str, metavar='PATH',
                        help='Checkpoint to load instead of the best epoch '
                             'in <model_dir>')
    parser.add_argument('--profile', action='store_true',
                        help='Also report MACs and parameters (needs ptflops)')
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
    assert last_epoch >= 0, 'No checkpoint found in ' + model_dir
    return last_epoch


def get_checkpoint(model_dir):
    if os.path.isfile(os.path.join(model_dir, 'loss.json')):
        epoch = get_best_epoch(model_dir)
        print('Best epoch:', epoch)
    else:
        epoch = get_last_epoch(model_dir)
    return os.path.join(model_dir, 'checkpoint_{:03d}.pt'.format(epoch)), epoch


def print_profile(model, clip_len, crop_dim):
    from ptflops import get_model_complexity_info

    macs, params = get_model_complexity_info(
        model._model, (clip_len, 3, crop_dim, crop_dim),
        print_per_layer_stat=False, as_strings=True)
    print('MACs: {}, Params: {}'.format(macs, params))


def main(args):
    model_config_path = args.model_config or os.path.join(
        args.model_dir, 'model_config.json')

    # Released checkpoints only come with a model config
    config = {'modality': 'rgb', 'crop_dim': 224,
              'clip_len': load_json(model_config_path)['num_frames_clip']}
    config_path = os.path.join(args.model_dir, 'config.json')
    if os.path.isfile(config_path):
        config.update(load_json(config_path))
    print(config)

    dataset = args.dataset or config.get('dataset')
    assert dataset is not None, 'Dataset is required!'
    if dataset != config.get('dataset', dataset):
        print('Dataset mismatch: {} != {}'.format(dataset, config['dataset']))

    label_dir = args.label_dir or os.path.join('../data', dataset)
    classes = load_classes(os.path.join(label_dir, 'class.txt'))

    model, _ = build_model(args.model_choice, model_config_path, len(classes))

    checkpoint_path, epoch = args.checkpoint_path, None
    if checkpoint_path is None:
        checkpoint_path, epoch = get_checkpoint(args.model_dir)
    print('Loading checkpoint:', checkpoint_path)
    model.load(torch.load(checkpoint_path, map_location='cpu'))

    split_data = ActionSpotVideoDataset(
        classes, os.path.join(label_dir, '{}.json'.format(args.split)),
        args.frame_dir, config['modality'], config['clip_len'],
        overlap_len=0 if args.no_overlap else config['clip_len'] // 2,
        crop_dim=config['crop_dim'])

    pred_file = args.save_as
    if args.save:
        name = 'pred-{}'.format(args.split)
        if epoch is not None:
            name += '.{}'.format(epoch)
        pred_file = os.path.join(args.model_dir, name)
    if pred_file is not None:
        os.makedirs(os.path.dirname(pred_file) or '.', exist_ok=True)
        print('Saving predictions:', pred_file)

    # Run eval.py on the saved predictions to obtain mAP with and without NMS
    evaluate(model, split_data, args.split.upper(), classes, pred_file,
             calc_stats=False)

    if args.profile:
        print_profile(model, config['clip_len'], config['crop_dim'])


if __name__ == '__main__':
    main(get_args())
