import torch
import random
import numpy as np
import os
import warnings
import time
import torch.distributed as dist
from configs.configs import parse_configs
from tabulate import tabulate
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import traceback

from models import E2EModel, ASFormer, TDEEDModel, PESModel
from models.model_utils import make_data_parallel, get_num_parameters, load_pretrained_model, load_configs_from_json
from utils import Logger, AverageMeter, ProgressMeter
from utils.train_utils import reduce_tensor, to_python_float, print_nvidia_driver_version
from dataset.dataloader import create_test_dataloader, create_train_val_dataloader
from metrics_ln import PerFrameEntropyLoss, FrameMetrics, FramewiseMetrics
from ptflops import get_model_complexity_info
# torch.autograd.set_detect_anomaly(True)



CLASSES = [
    "far_court_bounce",
    "far_court_swing",
    "far_court_serve",
    "near_court_bounce",
    "near_court_swing",
    "near_court_serve",
]


def main():
    configs = parse_configs()
   
    rank = int(os.environ.get("RANK", 0))  # Default to 0 if RANK is not set

    if torch.cuda.is_available() and rank==0:
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    # Re-produce results
    if configs.seed is not None:
        random.seed(configs.seed)
        np.random.seed(configs.seed)
        torch.manual_seed(configs.seed)
        torch.cuda.manual_seed_all(configs.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    if configs.gpu_idx is not None:
        warnings.warn('You have chosen a specific GPU. This will completely '
                      'disable data parallelism.')

    try:
        main_worker(configs)
    except Exception as e:
        print("❌ Error occurred during training.")
        traceback.print_exc()  # prints the full traceback
        print(f"Exception: {e}")  # prints the error message only
        cleanup()



def main_worker(configs):

    configs.rank = int(os.environ["RANK"])
    configs.world_size = int(os.environ["WORLD_SIZE"])
    # Set the GPU for this process
    configs.gpu_idx = int(os.environ["LOCAL_RANK"])  # Rank within the current node
    configs.device = torch.device(f'cuda:{configs.gpu_idx}')

    print(f"Running on rank {configs.rank}, using GPU {configs.gpu_idx}")

    if configs.gpu_idx is not None:
        print("Use GPU: {} for training".format(configs.gpu_idx))
        configs.device = torch.device('cuda:{}'.format(configs.gpu_idx))


    if configs.distributed:
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            world_size=configs.world_size,
            rank=configs.rank
        )
        

    configs.is_master_node = (not configs.distributed) or (
            configs.distributed and (configs.rank % configs.ngpus_per_node == 0))

    if configs.is_master_node:
        logger = Logger(configs.logs_dir, configs.saved_fn, 'testing')
        logger.info('>>> Created a new logger')
        logger.info('>>> configs: {}'.format(configs))
        tb_writer = SummaryWriter(log_dir=os.path.join(configs.logs_dir, 'tensorboard'))
    else:
        logger = None
        tb_writer = None

    num_classes = configs.dataset_num_classes[configs.dataset_choice]
    num_frames = configs.num_frames
    
    if configs.model_choice == 'E2E':
        print("Building E2E model...")
        model = E2EModel(configs.model_config)
    elif configs.model_choice == 'PESModel':
        print("Building PES model...")
        model = PESModel(num_classes=num_classes, num_clips=num_frames, mode='gsm')
    elif configs.model_choice == 'ASFormer':
        print("Building E2E model...")
        # parameters obtained from E2E github 
        model = ASFormer(num_decoders=3, num_layers=10, r1=2, r2=2, num_f_maps=64, input_dim=712, num_classes=num_classes, channel_masking_rate=0.3)
    elif configs.model_choice == 'TDEED':
        print("Building TDEED Model")
        model = TDEEDModel(num_classes=num_classes, num_clips=num_frames)
    else:
        raise ValueError(f"Unknown model choice: {configs.model_choice}")
    
    # load pretrained mdel 
    if configs.pretrained_path is not None:
        model = load_pretrained_model(model, configs.pretrained_path, configs.gpu_idx)
        
    # Move model to device before broadcasting
    model = model.to(configs.device)
    print(f"Rank {configs.rank}: Model built with {sum(p.numel() for p in model.parameters())} parameters.")

    macs, params = get_model_complexity_info(model, (100, 3,224,224), print_per_layer_stat=False, as_strings=True)
    flops = macs_str_to_flops(macs)
    print(f"MACs: {macs}, Params: {params}, FLOPs: {flops:.2e}")

    alpha_stack = []
    for name, param in model.named_parameters():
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

    try:
        model = make_data_parallel(model, configs)
        print("Model made parallel successfully.")
    except RuntimeError as e:
        print(f"Runtime error during parallelization: {e}")
        exit()
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        raise

    if configs.is_master_node:
        num_parameters = get_num_parameters(model)
        logger.info('number of trained parameters of the model: {}'.format(num_parameters))

    if logger is not None:
        logger.info(">>> Loading dataset & getting dataloader...")
    # Create dataloader, option with normal data

    test_loader = create_test_dataloader(configs)
    # _, test_loader, _ = create_train_val_dataloader(configs)

    # Print the number of samples for this GPU/worker
    print(f"GPU {configs.gpu_idx} (Rank {configs.rank}): {len(test_loader.dataset)} samples total, {len(test_loader.sampler)} samples for this GPU")
    
    if logger is not None:
        logger.info('number of batches in test set: {}'.format(len(test_loader)))

    loss_func = PerFrameEntropyLoss(num_classes=7).to(configs.device)
    evaluation_func = FramewiseMetrics(num_classes=7, tolerance=configs.tolerance)

    test_loss, _ = test(test_loader, model, loss_func, evaluation_func, configs, logger)

    if tb_writer is not None:
        tb_writer.close()
    if configs.distributed:
        cleanup()

def cleanup():
    dist.destroy_process_group()


def test(val_loader, model, loss_func, evaluation_metric, configs, logger):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')

    progress = ProgressMeter(len(val_loader), [batch_time, data_time, losses],
                             prefix="Evaluate - Epoch:")
    # switch to evaluate mode
    batch_size = configs.batch_size
    model.eval()
    with torch.no_grad():
        start_time = time.time()
        for batch_idx, data in enumerate(tqdm(val_loader)):
            data_time.update(time.time() - start_time)

            frames, labels = data['frames'], data['labels']
            frames = frames.to(configs.device, dtype=torch.float)
            labels = labels.to(configs.device, dtype=torch.float)
            video_name = data['video_name']
            start_frame = data['start_frame']
            end_frame = data['end_frame']

            with torch.autocast(device_type='cuda'):
                outputs = model(frames) 

            loss = loss_func(outputs, labels)
            evaluation_metric.update(outputs, labels, video_name, start_frame)
            # For torch.nn.DataParallel case
            if (not configs.distributed) and (configs.gpu_idx is None):
                loss = torch.mean(loss)

            if configs.distributed:
                reduced_loss = reduce_tensor(loss, configs.world_size)
            else:
                reduced_loss = loss

            losses.update(to_python_float(reduced_loss), batch_size)
            # measure elapsed time
            torch.cuda.synchronize()
            batch_time.update(time.time() - start_time)

            # Log message
            if logger is not None:
                if ((batch_idx + 1) % configs.print_freq) == 0:
                    logger.info(progress.get_message(batch_idx))

            start_time = time.time()
        
        mAPs, ap_per_class, all_f1_stats = evaluation_metric.compute()
        # Compute average mAP across tolerances
        avg_map = sum(mAPs) / len(mAPs)

        evaluation_metric.print_report(CLASSES, logger)
        if logger is not None:
            logger.info(f"overall evaluation performance loss:{losses.avg:4e}")

    return losses.avg, avg_map

def macs_str_to_flops(macs_str):
    units = {'K': 1e3, 'M': 1e6, 'G': 1e9}
    number, unit = macs_str.strip().split(' ')[0], macs_str.strip().split(' ')[1]
    value = float(number)
    multiplier = units[unit[0].upper()]
    return 2 * value * multiplier  # FLOPs


if __name__ == '__main__':
    main()

    # import json
    # with open('configs/model_configs/e2e_200_deephgsm.json', 'r') as f:
    #     model_configs = json.load(f)
    # model = E2EModel(model_configs)
    # model = load_pretrained_model(model, '../checkpoints/E2E_Reg200_(DHGSM)/E2E_Reg200_(DHGSM)_best.pth', None)
    # alpha_stack = []
    # for name, param in model.named_parameters():
    #     if name.endswith(".alpha"):
    #         alpha_array = param.data.cpu().numpy()  # shape: (6,)
    #         print(f"{name} →", alpha_array)
    #         alpha_stack.append(alpha_array)

    # if alpha_stack:
    #     alpha_stack = np.stack(alpha_stack)  # shape: (num_layers, 6)
    #     position_wise_mean = alpha_stack.mean(axis=0)  # shape: (6,)
    #     print("Position-wise alpha means:", position_wise_mean)
    # else:
    #     print("No alpha parameters found.")

 

