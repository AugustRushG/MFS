import copy
import os
import math

import torch
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau, LambdaLR, LinearLR, CosineAnnealingLR, ChainedScheduler
import torch.distributed as dist
import subprocess

def print_nvidia_driver_version():
    try:
        # Run nvidia-smi command and capture the output
        nvidia_smi_output = subprocess.check_output(['nvidia-smi']).decode('utf-8')
        # Extract the driver version from the output
        for line in nvidia_smi_output.split('\n'):
            if 'Driver Version' in line:
                print("NVIDIA Driver Version:")
                print(line.strip())
                return
        print("NVIDIA driver version not found in nvidia-smi output.")
    except FileNotFoundError:
        print("nvidia-smi is not installed or NVIDIA drivers are not found.")
    except Exception as e:
        print(f"An error occurred: {e}")


def create_optimizer(configs, model):
    """Create optimizer for training process"""
    if hasattr(model, 'module'):
        train_params = [param for param in model.module.parameters() if param.requires_grad]
    else:
        train_params = [param for param in model.parameters() if param.requires_grad]

    if configs.optimizer_type == 'sgd':
        optimizer = torch.optim.SGD(train_params, lr=configs.lr, momentum=configs.momentum,
                                    weight_decay=configs.weight_decay)
    elif configs.optimizer_type == 'adam':
        optimizer = torch.optim.Adam(train_params, lr=configs.lr, weight_decay=configs.weight_decay)
    elif configs.optimizer_type == 'adamw':
        optimizer = torch.optim.AdamW(train_params, lr=configs.lr, weight_decay=configs.weight_decay)
    else:
        assert False, "Unknown optimizer type"

    return optimizer


def create_optimizer_for_FT(configs, model):
    """Create optimizer for fine-tuning process"""
    if hasattr(model, 'module'):
        prediction_params = [param for name, param in model.module.named_parameters() if 'prediction' in name]
        feature_extractor_params = [param for name, param in model.module.named_parameters() if 'feature_extractor' in name]
    else:
        prediction_params = [param for name, param in model.named_parameters() if 'prediction' in name]
        feature_extractor_params = [param for name, param in model.named_parameters() if 'feature_extractor' in name]

    print(f"Encoder params: {len(feature_extractor_params)} | Prediction head: {len(prediction_params)}")

    optimizer = torch.optim.AdamW([{"params": feature_extractor_params, "lr": configs.lr * 0.01},
                                   {"params": prediction_params, "lr": configs.lr}], 
                                  lr=configs.lr, weight_decay=configs.weight_decay)


    return optimizer


def create_lr_scheduler(optimizer, configs):
    """Create a learning rate scheduler with an optional warm-up period.
    
    If configs.warm_up_epochs is 0, no warm-up is applied.
    
    Args:
        optimizer: The optimizer to schedule.
        configs: A configuration object/dictionary with required attributes:
            - lr_type: one of ['step_lr', 'plateau', 'cosin']
            - warm_up_epochs: int, number of warmup epochs (if 0, no warmup)
            - num_epochs: total number of epochs
            - lr_step_size, lr_factor, lr_patience, start_epoch, etc.
        num_steps_per_epoch: Number of iterations (batches) per epoch.
    
    Returns:
        lr_scheduler: The constructed learning rate scheduler.
    """
    warmup_iters = configs.warm_up_epochs

    if configs.lr_type == 'step_lr':
        main_scheduler = StepLR(optimizer, step_size=configs.lr_step_size, gamma=configs.lr_factor)
        if warmup_iters > 0:
            warmup_scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_iters)
            lr_scheduler = ChainedScheduler([warmup_scheduler, main_scheduler])
        else:
            lr_scheduler = main_scheduler

    elif configs.lr_type == 'plateau':
        # Note: ReduceLROnPlateau is metric-based, so chaining is not ideal.
        lr_scheduler = ReduceLROnPlateau(optimizer, factor=configs.lr_factor, patience=configs.lr_patience, mode='max')

    elif configs.lr_type == 'cosin':
        # Use cosine annealing after warm-up.
        cosine_epochs = configs.num_epochs - configs.warm_up_epochs
        if warmup_iters > 0:
            warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_iters)
            main_scheduler = CosineAnnealingLR(optimizer, T_max=cosine_epochs, eta_min=configs.min_lr)
            lr_scheduler = ChainedScheduler([warmup_scheduler, main_scheduler])
        else:
            lr_scheduler = CosineAnnealingLR(optimizer, T_max=cosine_epochs, eta_min=configs.min_lr)
        lr_scheduler.last_epoch = configs.start_epoch - 1  # For resuming training.
    else:
        raise TypeError("Unsupported lr_type: {}".format(configs.lr_type))
    
    return lr_scheduler

def get_saved_state(model, optimizer, lr_scheduler, epoch, configs, best_val_loss, earlystop_count):
    """Get the information to save with checkpoints"""
    if hasattr(model, 'module'):
        model_state_dict = model.module.state_dict()
    else:
        model_state_dict = model.state_dict()
    saved_state = {
        'epoch': epoch,
        'configs': configs,
        'optimizer': copy.deepcopy(optimizer.state_dict()),
        'lr_scheduler': lr_scheduler.state_dict(),
        'state_dict': model_state_dict,
        'best_val_loss': best_val_loss,
        'earlystop_count': earlystop_count,
    }

    return saved_state

def save_checkpoint(checkpoints_dir, saved_fn, saved_state, is_best, epoch):
    """Save checkpoint every epoch only is best model or after every checkpoint_freq epoch"""
    if is_best:
        save_path = os.path.join(checkpoints_dir, '{}_best.pth'.format(saved_fn))
    else:
        save_path = os.path.join(checkpoints_dir, '{}_epoch_{}.pth'.format(saved_fn, epoch))

    torch.save(saved_state, save_path)
    print('save a checkpoint at {}'.format(save_path))

def reduce_tensor(tensor, world_size):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= world_size
    return rt

def to_python_float(t):
    if hasattr(t, 'item'):
        return t.item()
    else:
        return t[0]
    


