import argparse
import time
import torchvision
from torch.cuda import amp
import numpy as np
import torch.nn.parallel
import torch.optim
from sklearn.metrics import confusion_matrix
from video_action_reco.dataset import VideoDataset
from video_action_reco.models import VideoModel
from video_action_reco.transform import GroupNormalize, GroupScale, GroupCenterCrop, Stack, ToTorchFormatTensor, rand_augment_transform, GroupMultiScaleCrop, GroupRandomHorizontalFlip
from video_action_reco.dataset_videos import return_dataset

import pdb
from torch.nn import functional as F
import sys
import pickle as pkl
import json


# options
parser = argparse.ArgumentParser(
    description="GSF testing on the full validation set")
parser.add_argument('--dataset', type=str, choices=['something-v1', 'something-v2', 'diving48', 'kinetics400'])
parser.add_argument('--checkpoint_path', type=str)
parser.add_argument('--device', type=str, default='cuda',)
parser.add_argument('--split', type=str, default="val")
parser.add_argument('--arch', type=str, default="bninception")
parser.add_argument('--save_scores', default=False, action="store_true")
parser.add_argument('--test_segments', type=int, default=8)
parser.add_argument('--max_num', type=int, default=-1)
parser.add_argument('--test_crops', type=int, default=1)
parser.add_argument('--input_size', type=int, default=0)
parser.add_argument('--crop_fusion_type', type=str, default='avg')
parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                    help='number of data loading workers (default: 4)')
parser.add_argument('--gpus', nargs='+', type=int, default=None)
parser.add_argument('--num_clips',type=int, default=1,help='Number of clips sampled from a video')
parser.add_argument('--softmax', type=int, default=0)
parser.add_argument('--with_amp', default=False, action="store_true")
parser.add_argument('--frame_interval', type=int, default=5)


parser.add_argument('--model_config_file', type=str, default='./configs/var_model_configs/resnet50_hagsm.json')

args = parser.parse_args()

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
         correct_k = correct[:k].view(-1).float().sum(0)
         res.append(correct_k.mul_(100.0 / batch_size))
    return res

args.train_list, args.val_list, args.root_path, prefix = return_dataset(args.dataset, args.split)
print(args.train_list, args.val_list)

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
    args.rgb_prefix = 'img_{:05d}.jpg'
    rgb_read_format = ''
else:
    raise ValueError('Unknown dataset '+args.dataset)

model_configs = json.load(open(args.model_config_file, 'r'))
model_configs['num_classes'] = num_class
net = VideoModel(model_configs)

checkpoint = torch.load(args.checkpoint_path)

base_dict = {'.'.join(k.split('.')[1:]): v for k,v in list(checkpoint['model_state_dict'].items())}
net.load_state_dict(base_dict, strict=True)

input_size = 224
crop_size = input_size
input_mean = [0.485, 0.456, 0.406]
input_std = [0.229, 0.224, 0.225]
scale_size = input_size * 256 // 224
normalize = GroupNormalize(input_mean, input_std, div=True)

test_transform = torchvision.transforms.Compose([
                    GroupScale(int(scale_size)),
                    GroupCenterCrop(crop_size),
                    Stack(False),
                    ToTorchFormatTensor(),
                    normalize,
                                                ])


data_loader = torch.utils.data.DataLoader(VideoDataset(args.root_path, args.val_list, num_segments=args.test_segments,
                                                       image_tmpl=args.rgb_prefix+rgb_read_format, test_mode=True,
                                                       transform=test_transform,
                                                       num_clips=args.num_clips, mode="val"),
                                          batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=True)

net = net.cuda()
net.eval()

data_gen = enumerate(data_loader)

total_num = len(data_loader.dataset)

def eval_video(video_data):
    i, data, label = video_data

    length = 3
    if args.num_clips > 1:
        input_var = data.view(-1, length, data.size(3), data.size(4)).cuda()
    else:
        input_var = data.view(-1, length, data.size(2), data.size(3)).cuda()
    with torch.autocast(device_type=args.device):
        # input_var shape: (T, C, H, W)
        num_segments_channels, channels, height, width = input_var.shape
        input_var = input_var.unsqueeze(0)  # Add batch dimension # [1, T, C, H, W]
        rst = net(input_var) # [1, num_classes]
        
    if args.softmax==1:
        # take the softmax to normalize the output to probability
        rst = F.softmax(rst)

    label = label[0]

    return i, rst, label


proc_start_time = time.time()

output_scores = np.zeros((total_num, num_class))
video_labels = np.zeros(total_num)
top1 = AverageMeter()
top5 = AverageMeter()

with torch.no_grad():
    for i, (data, label) in data_gen:
        rst = eval_video((i, data, label))
        video_labels[i] = rst[2].cpu().numpy()
        cnt_time = time.time() - proc_start_time
        output_scores[i] = rst[1].cpu().numpy()
        prec1, prec5 = accuracy(rst[1].to(args.device), rst[2].unsqueeze(0).to(args.device), topk=(1, 5))
        top1.update(prec1, 1)
        top5.update(prec5, 1)
        print('video {} done, total {}/{}, average {:.3f} sec/video, moving Prec@1 {:.3f} Prec@5 {:.3f}'.format(i, i+1,
                                                                        total_num,
                                                                        float(cnt_time) / (i+1), top1.avg, top5.avg))

video_pred = [np.argmax(x) for x in output_scores]
cf = confusion_matrix(video_labels, video_pred).astype(float)
cls_cnt = cf.sum(axis=1)
cls_hit = np.diag(cf)
cls_acc = cls_hit / cls_cnt
print('-----Evaluation of is finished------')
print('Class Accuracy {:.02f}%'.format(np.mean(cls_acc) * 100))
print('Overall Prec@1 {:.02f}% Prec@5 {:.02f}%'.format(top1.avg, top5.avg))


if args.save_scores:
    save_name = args.weights[:-8] + '_clips_' + str(args.num_clips) + '_crops_' + str(args.test_crops) + '.pkl'
    np.savez(save_name, scores=output_scores, labels=video_labels, predictions=np.array(video_pred), cf=cf)