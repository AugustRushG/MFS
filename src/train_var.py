import argparse 
import os
import time
import shutil
import torchvision
import torch.multiprocessing as mp
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
from torch.nn.utils import clip_grad_norm_
from torch.utils.tensorboard import SummaryWriter
from video_action_reco.models import VideoModel
from video_action_reco.dataset import VideoDataset
from video_action_reco.dataset_videos import return_dataset
from video_action_reco.learningrate import WarmupCosineLR
from video_action_reco.transform import GroupNormalize, GroupScale, GroupCenterCrop, Stack, ToTorchFormatTensor, rand_augment_transform, GroupMultiScaleCrop, GroupRandomHorizontalFlip

from utils.train_utils import create_lr_scheduler, create_optimizer
from utils.logger import Logger

from datetime import datetime
import os
import numpy
import pickle as pkl
from torch.cuda import amp
import json


torch.backends.cudnn.benchmark = True
torch.autograd.set_detect_anomaly(False)
torch.autograd.profiler.profile(False)
torch.autograd.profiler.emit_nvtx(False)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='something-v2',
                        choices=['something-v1', 'something-v2', 'diving48', 'kinetics400'],
                        help='dataset to use')
    parser.add_argument('--split', type=str, default='training')
    parser.add_argument('--model_config_file', type=str, default='./configs/var_model_configs/resnet50_hagsm.json')
    parser.add_argument('--save_dir', type=str, default='testing',)

    # Training parameters
    parser.add_argument('--device', type=str, default='cuda',)
    parser.add_argument('--lr', type=float, default=0.01, help='initial learning rate')
    parser.add_argument('--batch_size', type=int, default=64, help='batch size')
    parser.add_argument('--num_segments', type=int, default=8, help='number of segments')
    parser.add_argument('--num_epochs', type=int, default=60, help='number of total epochs to run')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay (default: 1e-4)')
    parser.add_argument('--momentum', type=float, default=0.9, help='momentum')
    parser.add_argument('--optimizer_type', type=str, default='adamw', choices=['sgd', 'adam', 'adamw'],)
    parser.add_argument('--warm_up_epochs', type=int, default=10, help='number of warmup epochs')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='minimum learning rate ratio')
    parser.add_argument('--lr_type', type=str, default='cosin', choices=['step_lr', 'plateau', 'cosin'], help='learning rate scheduler type')
    parser.add_argument('--start_epoch', type=int, default=0, help='manual epoch number (useful on restarts)')
    parser.add_argument("--loss_type", type=str, default='nll', choices=['nll', 'bce'], help='loss function type')
    parser.add_argument('--resume', type=str, default='', help='path to latest checkpoint (default: none)')
    parser.add_argument('--workers', type=int, default=8, help='number of data loading workers')
    parser.add_argument('--clip_gradient', type=float, default=20.0, help='gradient clipping max norm')

    parser.add_argument('--evaluate', action='store_true', default=False, help='evaluate model on validation set')
    parser.add_argument('--print_freq', type=int, default=100, help='print frequency')
    parser.add_argument('--eval_freq', type=int, default=1, help='evaluate model every eval_freq epochs')

    return parser.parse_args()

def main(args):

    if args.dataset == 'something-v1':
        num_class = 174
        args.rgb_prefix = ''
        rgb_read_format = "{:05d}.jpg"
    elif args.dataset == 'something-v2':
        num_class = 174
        args.rgb_prefix = ''
        rgb_read_format = "{:06d}.jpg"
    elif args.dataset == 'diving48':
        num_class = 48
        args.rgb_prefix = 'frame'
        rgb_read_format = "{:06d}.jpg"
    elif args.dataset == 'kinetics400':
        num_class = 400
        args.rgb_prefix = 'img_'
        rgb_read_format = "{:05d}.jpg"
    else:
        raise ValueError('Unknown dataset '+args.dataset)

    log_dir = os.path.join('../var_logs', args.dataset)
    save_dir = os.path.join(log_dir, args.save_dir)
    args.store_name = args
    print(f'save_dir: {save_dir}')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    logger = Logger(save_dir, args.save_dir, 'training')

    writer = SummaryWriter(save_dir)

    args.train_list, args.val_list, args.root_path, prefix = return_dataset(args.dataset, args.split)

    if 'something' in args.dataset:
        # label transformation for left/right categories
        target_transforms = {86: 87, 87: 86, 93: 94, 94: 93, 166: 167, 167: 166}
        print('Target transformation is enabled....')
    else:
        target_transforms = None

    
    model_configs = json.load(open(args.model_config_file, 'r'))
    model_configs['num_classes'] = num_class
    model_configs['clip_len'] = args.num_segments
    model_configs['lr'] = args.lr
    model_configs['batch_size'] = args.batch_size
    model_configs['num_epochs'] = args.num_epochs

    model = VideoModel(model_configs)
    model_config_save_path = os.path.join(save_dir, 'model_config.json')
    with open(model_config_save_path, 'w') as f:
        json.dump(model_configs, f, indent=4)

    optimizer = create_optimizer(args, model)
    lr_scheduler = create_lr_scheduler(optimizer, args)

   
    scaler = torch.amp.GradScaler()

    model = model.cuda()
    model = torch.nn.DataParallel(model).cuda()



    # if using resnet 
    input_size = 224
    crop_size = input_size
    input_mean = [0.485, 0.456, 0.406]
    input_std = [0.229, 0.224, 0.225]
    scale_size = input_size * 256 // 224
    normalize = GroupNormalize(input_mean, input_std, div=True)

    train_augmentation = torchvision.transforms.Compose([GroupMultiScaleCrop(input_size, [1, .875, .75, .66]),
                                            GroupRandomHorizontalFlip(is_flow=False,
                                                                        target_transform=target_transforms)])

    if args.resume:
        if os.path.isfile(args.resume):
            print(("=> loading checkpoint '{}'".format(args.resume)))
            checkpoint = torch.load(args.resume)
            args.start_epoch = checkpoint['epoch']
            best_prec1 = checkpoint['best_prec1']
            model.load_state_dict(checkpoint['model_state_dict'])
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
            for epoch in range(0, args.start_epoch):
                lr_scheduler.step()
            print(("=> loaded checkpoint '{}' (epoch {})"
                  .format(args.evaluate, checkpoint['epoch'])))
        else:
            print(("=> no checkpoint found at '{}'".format(args.resume)))
    
    train_transform = torchvision.transforms.Compose([
                        rand_augment_transform(config_str='rand-m9-mstd0.5', 
                                                hparams={'translate_const': 117, 'img_mean': (124, 116, 104)}
                                              ),
                        train_augmentation,
                        Stack(False),
                        ToTorchFormatTensor(),
                        normalize,
                                                    ])
    
    val_transform = torchvision.transforms.Compose([
                        GroupScale(int(scale_size)),
                        GroupCenterCrop(crop_size),
                        Stack(False),
                        ToTorchFormatTensor(),
                        normalize,
                                                    ])

    train_loader = torch.utils.data.DataLoader(
        VideoDataset(args.root_path, args.train_list, num_segments=args.num_segments,
                     image_tmpl=args.rgb_prefix+rgb_read_format,
                     transform=train_transform),
        batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        VideoDataset(args.root_path, args.val_list, num_segments=args.num_segments,
                     image_tmpl=args.rgb_prefix+rgb_read_format,
                     random_shift=False,
                     transform=val_transform, 
                    ),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, drop_last=False)

    # Get one batch from the DataLoader
    for data, label in train_loader:
        logger.info(f"Data shape: {data.shape}")
        logger.info(f"Label shape: {label.shape}")
        break  # only take the first batch

    # define loss function (criterion) and optimizer
    if args.loss_type == 'nll':
        print('Standard CE loss')
        criterion = torch.nn.CrossEntropyLoss().cuda()
    else:
        raise ValueError("Unknown loss type")

    if args.evaluate:
        validate(val_loader, model, criterion, iter=0, epoch=args.start_epoch,
                 logger=logger, writer=writer)
        return

    best_prec1 = 0
    for epoch in range(args.start_epoch, args.num_epochs):
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch + 1)
        train_prec1 = train(train_loader, model, criterion, optimizer, epoch, logger, writer=writer, scaler=scaler, args=args)
        lr_scheduler.step()

        # evaluate on validation set
        if (epoch + 1) % args.eval_freq == 0:
            prec1 = validate(val_loader, model, criterion, (epoch + 1) * len(train_loader), logger,
                                writer=writer, epoch=epoch, args=args)
            # remember best prec@1 and save checkpoint
            is_best = prec1 > best_prec1
            if is_best:
                logger.info(f'New best accuracy: {prec1:.3f} at epoch {epoch + 1}')
            best_prec1 = max(prec1, best_prec1)
            save_checkpoint({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
                'best_prec1': best_prec1,
                'current_prec1': prec1,
                'lr': optimizer.param_groups[-1]['lr'],
            }, is_best, save_dir)
        else:
            save_checkpoint({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
                'best_prec1': best_prec1,
                'current_prec1': train_prec1,
                'lr': optimizer.param_groups[-1]['lr'],
            }, False, save_dir)

def train(train_loader, model, criterion, optimizer, epoch, logger, writer, scaler, args):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # switch to train mode
    model.train()
    loss_summ = 0
    end = time.time()
    logger.info('>>>>>>> Start training <<<<<<<')
    for i, (input, target) in enumerate(train_loader):
        
        # measure data loading time
        data_time.update(time.time() - end)
        
        target = target.to(args.device, dtype=torch.long)
        input_var = input.to(args.device, dtype=torch.float)
        
        # compute output
        #################amp########################################
        with torch.autocast(device_type=args.device):
            batch_size, num_segments_channels, height, width = input_var.shape
            input_var = input_var.view(batch_size, args.num_segments, 3, height, width) # Reshape to (B, T, C, H, W)
            output = model(input_var)
            loss = criterion(output, target)

        loss_summ += loss.detach()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        # # clip gradients
        # total_norm = clip_grad_norm_(model.parameters(), args.clip_gradient)
        # if total_norm > args.clip_gradient:
        #     print(f"[Gradient Clipping] Norm before: {total_norm:.4f}, Clipped to: {args.clip_gradient}")

        
        # measure accuracy and record loss
        prec1, prec5 = accuracy(output.data, target, topk=(1,5))
        losses.update(loss_summ.data, input.size(0))
        top1.update(prec1, input.size(0))
        top5.update(prec5, input.size(0))

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        loss_summ = 0

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            output = ('Epoch: [{0}][{1}/{2}], lr: {lr:.5f}\t'
                        'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                        'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                        'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                        'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                        'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                epoch, i, len(train_loader), batch_time=batch_time,
                data_time=data_time, loss=losses, top1=top1, top5=top5, lr=optimizer.param_groups[-1]['lr']))
            writer.add_scalar('train/batch_loss', losses.avg, epoch * len(train_loader) + i)
            writer.add_scalar('train/batch_top1Accuracy', top1.avg, epoch * len(train_loader) + i)
            logger.info(output)
    writer.add_scalar('train/loss', losses.avg, epoch + 1)
    writer.add_scalar('train/top1Accuracy', top1.avg, epoch + 1)
    writer.add_scalar('train/top5Accuracy', top5.avg, epoch + 1)
    return top1.avg


def validate(val_loader, model, criterion, iter, logger, epoch, writer, args):
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # switch to evaluate mode
    model.eval()

    end = time.time()
    logger.info('>>>>>>> Start validation <<<<<<<')
    with torch.no_grad():
        for i, (input, target) in enumerate(val_loader):
            
            target = target.to(args.device, dtype=torch.long)
            input_var = input.to(args.device, dtype=torch.float)

            # compute output
            with torch.autocast(device_type=args.device):
                batch_size, num_segments_channels, height, width = input_var.shape
                input_var = input_var.view(batch_size, args.num_segments, -1, height, width) # Reshape to (B, T, C, H, W)
                output = model(input_var) # [B, num_classes]
                loss = criterion(output, target)

            # measure accuracy and record loss
            losses.update(loss.data, input.size(0))
            prec1, prec5 = accuracy(output.data, target, topk=(1,5))
            top1.update(prec1, input.size(0))
            top5.update(prec5, input.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()
            
            if i % args.print_freq == 0:
                output = ('Test: [{0}/{1}]\t'
                            'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                            'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                            'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                            'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                            i, len(val_loader), batch_time=batch_time, loss=losses,
                            top1=top1, top5=top5))
                logger.info(output)

    output = ('Testing Results: Prec@1 {top1.avg:.3f} Prec@5 {top5.avg:.3f} Loss {loss.avg:.5f}'
            .format(top1=top1, top5=top5, loss=losses))
    writer.add_scalar('test/loss', losses.avg, epoch + 1)
    writer.add_scalar('test/top1Accuracy', top1.avg, epoch + 1)
    writer.add_scalar('test/top5Accuracy', top5.avg, epoch + 1)
    logger.info(output + '\n')

    return top1.avg

def save_checkpoint(state, is_best, model_dir):
    os.makedirs(model_dir, exist_ok=True)
    checkpoint_path = os.path.join(model_dir, 'checkpoint.pth.tar')
    best_path = os.path.join(model_dir, 'best.pth.tar')

    torch.save(state, checkpoint_path)
    if is_best:
        shutil.copyfile(checkpoint_path, best_path)

def save_checkpoint_epoch(state, epoch, model_dir):
    torch.save(state, '%s_checkpoint_%d.pth.tar' % (model_dir, epoch))

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].contiguous().view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


if __name__ == '__main__':
    main(get_args())