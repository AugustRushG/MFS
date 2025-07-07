import torch
import argparse
import datetime
import os
import sys
from easydict import EasyDict as edict
import json

def make_folder(folder_name):
    os.makedirs(folder_name, exist_ok=True)

def parse_configs():
    parser = argparse.ArgumentParser(description='PIDA')
    parser.add_argument('--seed', type=int, default=2024,
                    help='re-produce the results with seed random')
    parser.add_argument('--working_dir', type=str, default='../', metavar='PATH',
                        help='the ROOT working directory')
    parser.add_argument('--saved_fn', type=str, default='logs', metavar='FN',
                        help='The name using for saving logs, models,...')
    parser.add_argument('--no_val', action='store_true',
                    help='If true, use all data for training, no validation set')
    parser.add_argument('--val-size', type=float, default=0.2,
                    help='The size of validation set')
    parser.add_argument('--num_samples', type=int, default=None,
                        help='Take a subset of the dataset to run and debug')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='mini-batch size (default: 8), this is the total'
                            'batch size of all GPUs on the current node when using'
                            'Data Parallel or Distributed Data Parallel')
    parser.add_argument('--num_workers', type=int, default=16,
                        help='Number of threads for loading data')
    parser.add_argument('--distributed', action='store_true', 
                       help="If using multiple GPUs for distributed training")
    parser.add_argument('--print_freq', type=int, default=100, metavar='N',
                        help='print frequency (default: 100)')
    parser.add_argument('--checkpoint_freq', type=int, default=5, metavar='N',
                        help='frequency of saving checkpoints (default: 5)')
    parser.add_argument('--earlystop_patience', type=int, default=None, metavar='N',
                        help='Early stopping the training process if performance is not improved within this value')
    parser.add_argument('--save_test_output', action='store_true',
                        help='If true, the image of testing phase will be saved')
    parser.add_argument('--pretrained_path', type=str, default=None, metavar='PATH',
                        help='the path of the pretrained checkpoint')
    parser.add_argument('--model_config', type=str, default=None, metavar='PATH',
                        help='path to the json file containing the model configuration')
    ### build detector
    parser.add_argument('--model_choice', type=str, required=False,
                        help="choice of model including wasb, tracknet, tracknetv2, mamba")

    
    
    ####################################################################
    ##############     Demonstration configurations     ###################
    ####################################################################
    parser.add_argument('--video_path', type=str, default=None, metavar='PATH',
                        help='the path of the video that needs to demo')
    parser.add_argument('--output_format', type=str, default='text', metavar='PATH',
                        help='the type of the demo output')
    parser.add_argument('--show_image', action='store_true',
                        help='If true, show the image during demostration')
    parser.add_argument('--save_demo_output', action='store_true',
                        help='If true, the image of demonstration phase will be saved')
    

    ####################################################################
    ##############     Training strategy            ###################
    ####################################################################
    parser.add_argument('--num_frames', type=int, default=1, metavar='N',
                        help='number of frames into model')
    parser.add_argument('--start_epoch', type=int, default=1, metavar='N',
                        help='the starting epoch')
    parser.add_argument('--val_start_epoch', type=int, default=10, metavar='N',
                        help='the starting epoch for validation')
    parser.add_argument('--num_epochs', type=int, default=30, metavar='N',
                        help='number of total epochs to run')
    parser.add_argument('--warm_up_epochs', type=int, default=0, metavar='N',
                        help='number of warm up epochs')
    parser.add_argument('--lr', type=float, default=1e-3, metavar='LR',
                        help='initial learning rate')
    parser.add_argument('--minimum_lr', type=float, default=1e-7, metavar='MIN_LR',
                        help='minimum learning rate during training')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='momentum')
    parser.add_argument('-wd', '--weight_decay', type=float, default=0, metavar='WD',
                        help='weight decay (default: 0)')
    parser.add_argument('--optimizer_type', type=str, default='adam', metavar='OPTIMIZER',
                        help='the type of optimizer, it can be sgd or adam or adamw')
    parser.add_argument('--loss_function', type=str, default='PCE',
                        help='the type of loss function, PCE means Per Frame Cross Entropy, TPCE means Temporal PCE, ')
    parser.add_argument('--lr_type', type=str, default='plateau', metavar='SCHEDULER',
                        help='the type of the learning rate scheduler (steplr or ReduceonPlateau)')
    parser.add_argument('--lr_factor', type=float, default=0.5, metavar='FACTOR',
                        help='reduce the learning rate with this factor')
    parser.add_argument('--lr_step_size', type=int, default=5, metavar='STEP_SIZE',
                        help='step_size of the learning rate when using steplr scheduler')
    parser.add_argument('--lr_patience', type=int, default=3, metavar='N',
                        help='patience of the learning rate when using ReduceoPlateau scheduler')
    parser.add_argument('--tolerance', type=int, nargs='+', default=[0, 1, 2], metavar='N',
                        help='list of tolerances for frames')
    parser.add_argument('--freeze_backbone', action='store_true',
                        help='If true, the backbone will be frozen')
    parser.add_argument('--dataset_choice', type=str, default='tennis', metavar='DC',
                        help='which dataset to use tt for table tennis, tennis for tennis')
    parser.add_argument('--smooth_labelling', action='store_true',
                        help='If true, smooth labelling is true')
    parser.add_argument('--mixup', action='store_true',
                        help='If true, mixup will be enabled')
    parser.add_argument('--audio', action='store_true',
                        help='If true, audio will be used')
    parser.add_argument("--num_frames_clip", type=int, default=100,
                        help="Number of frames in each clip")
    parser.add_argument("--overlap_rate", type=float, default=0.5,
                        help="Overlap rate between two clips in evaluation")
 
    

    ####################################################################
    ##############     Distributed Data Parallel            ############
    ####################################################################
    parser.add_argument('--world_size', default=-1, type=int, metavar='N',
                        help='number of nodes for distributed training')
    parser.add_argument('--rank', default=-1, type=int, metavar='N',
                        help='node rank for distributed training')
    parser.add_argument('--gpu_idx', default=None, type=int,
                        help='GPU index to use.')
    parser.add_argument('--no_cuda', action='store_true',
                        help='If true, cuda is not used.')
    parser.add_argument('--multiprocessing_distributed', action='store_true',
                        help='Use multi-processing distributed training to launch '
                             'N processes per node, which has N GPUs. This is the '
                             'fastest way to use PyTorch for either single node or '
                             'multi node data parallel training')

    configs = edict(vars(parser.parse_args()))
    ####################################################################
    ############## Hardware configurations ############################
    ####################################################################
    configs.device = torch.device('cpu' if configs.no_cuda else 'cuda')
    if configs.model_config:
        with open(configs.model_config, 'r') as f:
            configs.model_config = json.load(f)
    else:
        configs.model_config = {}
    
    configs.ngpus_per_node = torch.cuda.device_count()

    configs.pin_memory = True

    configs.fps = 25

    configs.results_dir = os.path.join(configs.working_dir, 'results', configs.saved_fn)
    configs.logs_dir = os.path.join(configs.working_dir, 'logs', configs.saved_fn)
    configs.checkpoints_dir = os.path.join(configs.working_dir, 'checkpoints', configs.saved_fn)

    ####################################################################
    ##############     Data configs            ###################
    ####################################################################

    # configs.dataset_dir = os.path.join(configs.working_dir, 'dataset')
    configs.tt_train_game_list = ['game_1', 'game_2', 'game_3', 'game_4', 'game_5']
    configs.tt_test_game_list = ['test_1', 'test_2', 'test_3', 'test_4', 'test_5', 'test_6', 'test_7']
   

    ###################################################################
    ##############          Tennis dataset
    ####################
    configs.tennis_dir = os.path.join('/home/s224705071/github/AS_PED/data/tennis')

    configs.tennis_label2idx = {
        "empty": 0, 
        "far_court_bounce": 1,
        "far_court_swing": 2,
        "far_court_serve": 3,
        "near_court_bounce": 4,
        "near_court_swing": 5,
        "near_court_serve": 6,
    }

    configs.fs_label2idx = {
        "empty": 0,
        "jump_landing" : 1,
        "jump_takeoff" : 2,
        "spin_landing" : 3,
        "spin_takeoff" : 4,
    }


    configs.tta_label2idx = {
        "empty": 0,
        "Serve" : 1,
        "Bounce" : 2,
        "Forehand" : 3,
        "Backhand" : 4,
        "Point Won": 5,
    }



    configs.contrastive_label2idx = {
    "tennis_empty": 0, 
    "near_court_serve": 1,
    "far_court_serve": 2,
    "near_court_bounce": 3,
    "far_court_bounce": 4,
    "near_court_swing": 5,
    "far_court_swing": 6,
    "tt_empty": 7,
    "bounce": 8,
    "net": 9,
    "DRIVE": 10,
    "PASS": 11,
    "soccer_empty": 12,
    "Bounce": 13,
    "tta_empty": 14,
    'jump_landing':15,
    'jump_takeoff':16,
    'spin_landing':17,
    'spin_takeoff':18,
    'fs_empty':19,
    }

    configs.dataset_num_classes = {
    'tennis': 7,     #  6 classes + 1 for background
    'fs_comp': 5,
    'fs_perf': 5,
    }

    configs.tta_training_match_list = ['24Paralympics_FRA_F9_Lei_AUS_v_Xiong_CHN', '24Paralympics_FRA_M4_Addis_AUS_v_Chaiwut_THA', '24Paralympics_FRA_M9_Ma_AUS_v_Didier_FRA']
    configs.tta_test_match_list = ['24Paralympics_FRA_M4_Addis_AUS_v_Chaiwut_THA']

    make_folder(configs.checkpoints_dir)
    make_folder(configs.logs_dir)
    make_folder(configs.results_dir)

    if configs.save_test_output:
        configs.saved_dir = os.path.join(configs.results_dir, configs.saved_fn)
        make_folder(configs.saved_dir)

    if configs.save_demo_output:
        configs.save_demo_dir = os.path.join(configs.results_dir, 'demo', configs.saved_fn)
        make_folder(configs.save_demo_dir)


    return configs


if __name__ == "__main__":
    configs = parse_configs()
    print(configs.working_dir)
    print(configs.model_config)
    print(datetime.date.today())
    print(datetime.datetime.now().year)
