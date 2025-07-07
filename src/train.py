import torch
import random
import numpy as np
import json
import os
import warnings
import time
import torch.distributed as dist
from tabulate import tabulate
from tqdm import tqdm
from torchinfo import summary
from torch.utils.tensorboard import SummaryWriter
import traceback

from configs.configs import parse_configs
from models import E2EModel, ASFormer, TDEEDModel
from models.model_utils import make_data_parallel, get_num_parameters, load_pretrained_model
from utils import Logger, AverageMeter, ProgressMeter
from utils.train_utils import create_optimizer, create_lr_scheduler, get_saved_state, save_checkpoint, reduce_tensor, to_python_float, print_nvidia_driver_version, create_optimizer_for_FT
from dataset.dataloader import create_train_val_dataloader
from metrics_ln import PerFrameEntropyLoss, FrameMetrics, TemporalPerFrameEntropyLoss, E2ELoss, FramewiseMetrics
from train_e2e import evaluate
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
            backend="nccl",
            init_method="env://",
            world_size=configs.world_size,
            rank=configs.rank
        )
        

    configs.is_master_node = (not configs.distributed) or (
            configs.distributed and (configs.rank % configs.ngpus_per_node == 0))

    if configs.is_master_node:
        logger = Logger(configs.logs_dir, configs.saved_fn, 'training')
        logger.info('>>> Created a new logger')
        logger.info('>>> configs: {}'.format(configs))
        config_dict = vars(configs)
        config_path = os.path.join(configs.logs_dir, "configs.json")
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=4, default=str)
            logger.info("Saved configuration to {}".format(config_path))
        tb_writer = SummaryWriter(log_dir=os.path.join(configs.logs_dir, 'tensorboard'))
    else:
        logger = None
        tb_writer = None
    
    num_classes = configs.dataset_num_classes[configs.dataset_choice]
    if configs.model_choice == 'E2E':
        print("Building E2E model...")
        model = E2EModel(configs.model_config)
    elif configs.model_choice == 'ASFormer':
        print("Building ASFormer model...")
        # parameters obtained from E2E github 
        model = ASFormer(num_decoders=3, num_layers=10, r1=2, r2=2, num_f_maps=64, input_dim=712, num_classes=num_classes, channel_masking_rate=0.3)
    elif configs.model_choice == 'TDEED':
        print("Building TDEED model...")
        model = TDEEDModel(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model choice: {configs.model_choice}")
    
    # load pretrained mdel 
    if configs.pretrained_path is not None:
        model = load_pretrained_model(model, configs.pretrained_path, configs.gpu_idx)
    # Move model to device before broadcasting
    model = model.to(configs.device)

    num_frames_clip = configs.model_config['num_frames_clip']
    if logger is not None:
        # Here input_size matches your forward signature: [B, T, C, H, W]
        model_summary = summary(
            model,
            input_size=(
                configs.batch_size,
                num_frames_clip,
                3,    # channels
                224,  # height
                224   # width
            ),
            depth=4,  # how many nested levels to show
            col_names=("input_size", "output_size", "num_params", "trainable"),
            device=str(configs.device)
        )
        # summary(...) returns a Summary object whose __str__ is the pretty table
        logger.info(f"\n{model_summary}")
    
    print(f"Rank {configs.rank}: Model built with {sum(p.numel() for p in model.parameters())} parameters.")

    try:
        model = make_data_parallel(model, configs)
        print("Model made parallel successfully.")
    except RuntimeError as e:
        print(f"Runtime error during parallelization: {e}")
        exit()
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        raise


    train_loader, val_loader, train_sampler = create_train_val_dataloader(configs)
    # train_loader, val_loader, train_sampler, classes, val_data_frames = create_e2e_train_val_dataloader(configs)

    # Print the number of samples for this GPU/worker
    if configs.distributed:
        print(f"GPU {configs.gpu_idx} (Rank {configs.rank}): {len(train_loader.dataset)} samples total, {len(train_loader.sampler)} samples for this GPU")
    
    # optimizer = create_optimizer_for_FT(configs, model)
    optimizer = create_optimizer(configs, model)
    lr_scheduler = create_lr_scheduler(optimizer, configs)
    scaler = torch.amp.GradScaler()
    best_val_metric = 0
    earlystop_count = 0
    is_best = False


    if configs.is_master_node:
        num_parameters = get_num_parameters(model)
        logger.info('number of trained parameters of the model: {}'.format(num_parameters))

    if logger is not None:
        logger.info(">>> Loading dataset & getting dataloader...")
    # Create dataloader, option with normal data

    if logger is not None:
        frames, labels = next(iter(train_loader))['frames'], next(iter(train_loader))['labels']
        logger.info(f"frames shape: {frames.shape}, labels shape: {labels.shape}")
       
    if logger is not None:
        logger.info('number of batches in train set: {}'.format(len(train_loader)))
        if val_loader is not None:
            logger.info('number of batches in val set: {}'.format(len(val_loader)))

    
    for epoch in range(configs.start_epoch, configs.num_epochs + 1):
        if logger is not None:
            logger.info('{}'.format('*-' * 40))
            logger.info('{} {}/{} {}'.format('=' * 35, epoch, configs.num_epochs, '=' * 35))
            logger.info('{}'.format('*-' * 40))
            for i, param_group in enumerate(optimizer.param_groups):
                lr = param_group['lr']
                logger.info(f'>>> Param Group {i + 1}: learning rate = {lr:.2e}')

        if configs.distributed:
            train_sampler.set_epoch(epoch)
        # train for one epoch

        if configs.loss_function == 'PCE':
            loss_func = PerFrameEntropyLoss(num_classes=num_classes).to(configs.device)
            # loss_func = E2ELoss(num_classes=num_classes).to(configs.device)
            print("Using PerFrameEntropyLoss")
        elif configs.loss_function == 'TPCE':
            loss_func = TemporalPerFrameEntropyLoss(num_classes=num_classes).to(configs.device)
            print("Using TemporalPerFrameEntropyLoss")
        else:
            print("Loss function not supported")
            raise ValueError(f"Unknown loss function: {configs.loss_function}")
        # evaluation_func = FrameMetrics(num_classes=num_classes, tolerance=configs.tolerance)
        evaluation_func = FramewiseMetrics(num_classes=num_classes, tolerance=configs.tolerance)
    
        train_loss = train_one_epoch(train_loader, model, optimizer, loss_func, scaler, epoch, configs, logger)
        loss_dict = {'train': train_loss}
        val_loss, val_metric = 0, 0
        if configs.no_val == False and epoch>=configs.val_start_epoch:
            val_loss, val_metric = evaluate_one_epoch(val_loader, model, loss_func, evaluation_func, epoch, configs, logger)
            # val_loss, val_metric = e2e_evaluate_one_epoch(model, val_data_frames, classes, logger)
            is_best = val_metric > best_val_metric
            best_val_metric = max(val_metric, best_val_metric)
            loss_dict['val'] = best_val_metric

        # Write tensorboard
        if tb_writer is not None:
            tb_writer.add_scalars('Loss', loss_dict, epoch)
        # Save checkpoint
        if configs.is_master_node:
            saved_state = get_saved_state(model, optimizer, lr_scheduler, epoch, configs, best_val_metric,
                                        earlystop_count)
            
            # Save checkpoint if it's the best
            if is_best:
                save_checkpoint(configs.checkpoints_dir, configs.saved_fn, saved_state, is_best=True, epoch=epoch)
                logger.info(f"New highest Metric {best_val_metric}, Best checkpoint has been saved at epoch {epoch}")
            
            # Save checkpoint based on checkpoint frequency
            if (epoch % configs.checkpoint_freq) == 0:
                save_checkpoint(configs.checkpoints_dir, configs.saved_fn, saved_state, is_best=False, epoch=epoch)
                logger.info(f"Checkpoint has been saved at epoch {epoch}")
        # Check early stop training
        if configs.earlystop_patience is not None:
            earlystop_count = 0 if is_best else (earlystop_count + 1)
            print_string = ' |||\t earlystop_count: {}'.format(earlystop_count)
            if configs.earlystop_patience <= earlystop_count:
                print_string += '\n\t--- Early stopping!!!'
                break
            else:
                print_string += '\n\t--- Continue training..., earlystop_count: {}'.format(earlystop_count)
            if logger is not None:
                logger.info(print_string)
        # Adjust learning rate
        if configs.lr_type == 'plateau':
            lr_scheduler.step(val_metric)
        else:
            lr_scheduler.step()

    if tb_writer is not None:
        tb_writer.close()
    if configs.distributed:
        cleanup()

def cleanup():
    dist.destroy_process_group()

def train_one_epoch(train_loader, model, optimizer, loss_func, scaler, epoch, configs, logger):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')

    progress = ProgressMeter(len(train_loader), [batch_time, data_time, losses],
                             prefix="Train - Epoch: [{}/{}]".format(epoch, configs.num_epochs))

    # switch to train mode
    model.train()
    start_time = time.time()
    batch_size = configs.batch_size
    for batch_idx, data in enumerate(tqdm(train_loader)):
        data_time.update(time.time() - start_time)

        frames, labels = data['frames'], data['labels']
        frames = frames.to(configs.device, dtype=torch.float)
        labels = labels.to(configs.device, dtype=torch.float)

        with torch.autocast(device_type='cuda'):
            outputs = model(frames) 

        loss = loss_func(outputs, labels)

        # For torch.nn.DataParallel case
        if (not configs.distributed) and (configs.gpu_idx is None):
            loss = torch.mean(loss)

        # zero the parameter gradients
        optimizer.zero_grad()
        # compute gradient and perform backpropagation
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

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

    return losses.avg

def evaluate_one_epoch(val_loader, model, loss_func, evaluation_metric, epoch, configs, logger):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')

    progress = ProgressMeter(len(val_loader), [batch_time, data_time, losses],
                             prefix=f"Evaluate - Epoch: [{epoch}/{configs.num_epochs}]")

    model.eval()
    batch_size = configs.batch_size
    local_results = []

    with torch.no_grad():
        start_time = time.time()
        for batch_idx, data in enumerate(tqdm(val_loader)):
            data_time.update(time.time() - start_time)

            frames, labels = data['frames'], data['labels']
            video_names = data['video_name']
            start_frames = data['start_frame']

            frames = frames.to(configs.device, dtype=torch.float)
            labels = labels.to(configs.device, dtype=torch.float)

            with torch.autocast(device_type='cuda'):
                outputs = model(frames)

            loss = loss_func(outputs, labels)

            # Reduce loss across GPUs
            if configs.distributed:
                reduced_loss = reduce_tensor(loss, configs.world_size)
            else:
                reduced_loss = loss.mean() if loss.ndim > 0 else loss

            # Always collect local results per clip
            for b in range(outputs.shape[0]):
                local_results.append({
                    'video_name': video_names[b],
                    'start_frame': start_frames[b],
                    'preds': outputs[b].detach().cpu(),
                    'gts': labels[b].detach().cpu(),
                })

            losses.update(to_python_float(reduced_loss), batch_size)
            torch.cuda.synchronize()
            batch_time.update(time.time() - start_time)

            if logger and ((batch_idx + 1) % configs.print_freq == 0):
                logger.info(progress.get_message(batch_idx))

            start_time = time.time()

        # === Post-processing & Evaluation ===
        if configs.distributed:
            all_results = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(all_results, local_results)
            merged_results = [item for sublist in all_results for item in sublist]
        else:
            merged_results = local_results

        # Compute metrics only on rank 0
        if not configs.distributed or dist.get_rank() == 0:
            evaluation_metric.reset()
            for item in merged_results:
                evaluation_metric.update(
                    preds=item['preds'].unsqueeze(0),
                    gts=item['gts'].unsqueeze(0),
                    video_names=[item['video_name']],
                    start_frames=[item['start_frame']]
                )
            mAPs, ap_per_class, all_f1_stats = evaluation_metric.compute()
            avg_map = sum(mAPs[1:]) / len(mAPs[1:])
            evaluation_metric.print_report(CLASSES, logger)
        else:
            avg_map = 0.0

        # Sync avg_map to all processes
        avg_map = torch.tensor(avg_map, device=configs.device)
        if configs.distributed:
            dist.broadcast(avg_map, src=0)
        avg_map = avg_map.item()

    if logger is not None:
        logger.info(f"overall evaluation performance loss: {losses.avg:.4e}, overall mAP: {avg_map:.4e}")
    return losses.avg, avg_map

def e2e_evaluate_one_epoch(model, val_data_frames, classes, logger, pred_file = None):
    net = model.module if hasattr(model, 'module') else model
    val_mAP = evaluate(net, val_data_frames, 'VAL', classes,
                                    pred_file, save_scores=False)
    
    if logger is not None:
        logger.info(f"overall evaluation mAP:{val_mAP:4e}")
    return 0, val_mAP

if __name__ == '__main__':
    main()

