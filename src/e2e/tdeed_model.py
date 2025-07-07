"""
File containing the main model.
"""

#Standard imports
import torch
from torch import nn
import timm
import torchvision.transforms as T
from contextlib import nullcontext
from tqdm import tqdm
import random
import torch.nn.functional as F
import math

import torchvision.models as tv_models
from torchvision.models import ResNet18_Weights, ResNet50_Weights

#Local imports
from .common import BaseRGBModel
from e2e.modules import EDSGPMIXERLayers, FCLayers, FC2Layers, step, process_prediction, process_double_head, process_labels
from models.shift import make_temporal_shift

class TDEEDModel(BaseRGBModel):

    class Impl(nn.Module):

        def __init__(self, args):
            super().__init__()
            self._modality = args['modality']
            assert self._modality == 'rgb', 'Only RGB supported for now'
            self._clip_len = args['num_frames_clip']
            self._temp_arch = args['temporal_arch']
            assert self._temp_arch in ['ed_sgp_mixer'], 'Only ed_sgp_mixer supported for now'
            self._radi_displacement = args['radi_displacement']
            self._feature_arch = args['feature_arch']
            # assert 'rny' in self._feature_arch, 'Only rny supported for now'
            self._double_head = False

            if self._feature_arch.startswith(('rny002', 'rny008')):
                features = timm.create_model({
                    'rny002': 'regnety_002',
                    'rny008': 'regnety_008',
                }[self._feature_arch.rsplit('_', 1)[0]], pretrained=True)
                feat_dim = features.head.fc.in_features

                # Remove final classification layer
                features.head.fc = nn.Identity()
                self._d = feat_dim
            elif self._feature_arch.startswith('resnet'):
                if self._feature_arch == 'resnet18':
                    features = tv_models.resnet18(weights=ResNet18_Weights.DEFAULT)
                elif self._feature_arch == 'resnet50':
                    features = tv_models.resnet50(weights=ResNet50_Weights.DEFAULT)
                else:
                    raise ValueError(f"Unsupported feature architecture: {self._feature_arch}")

                feat_dim = features.fc.in_features


                # Remove final classification layer
                features.fc = nn.Identity()
                self._d = feat_dim

            else:
                raise NotImplementedError(args._feature_arch)

            # Add Temporal Shift Modules
            self._require_clip_len = -1
            temporal_shift_mode = args['temporal_shift_mode']
            if temporal_shift_mode is not None:
                # Add Temporal Shift Modules
                if temporal_shift_mode == 'hgsm' or temporal_shift_mode == 'hgsf' or temporal_shift_mode == 'hagsm':
                   module_config  = {'dilations': args['dilations'], 'num_heads': args['num_heads']}
                else :
                   module_config = None
                make_temporal_shift(features, self._clip_len, mode=temporal_shift_mode, configs=module_config)
                self._require_clip_len = self._clip_len

            self._features = features
            self._feat_dim = self._d
            feat_dim = self._d

            #Positional encoding
            self.temp_enc = nn.Parameter(torch.normal(mean = 0, std = 1 / self._require_clip_len, size = (self._require_clip_len, self._d)))
            
            if self._temp_arch == 'ed_sgp_mixer':
                self._temp_fine = EDSGPMIXERLayers(feat_dim, self._require_clip_len, num_layers=args['n_layers'], ks = args['sgp_ks'], k = args['sgp_r'], concat = True)
                self._pred_fine = FCLayers(self._feat_dim, args['num_classes']+1)
            else:
                raise NotImplementedError(self._temp_arch)
            
            if self._radi_displacement > 0:
                self._pred_displ = FCLayers(self._feat_dim, 1)
            
        def forward(self, x):
            
            batch_size, true_clip_len, channels, height, width = x.shape

            x = x.view(-1, channels, height, width)

            clip_len = true_clip_len
                        
            im_feat = self._features(
                x.view(-1, channels, height, width)
            ).reshape(batch_size, clip_len, self._d)

            im_feat = im_feat + self.temp_enc.expand(batch_size, -1, -1)

            if self._temp_arch == 'ed_sgp_mixer':
                im_feat = self._temp_fine(im_feat)
                if self._radi_displacement > 0:
                    displ_feat = self._pred_displ(im_feat).squeeze(-1)
                    im_feat = self._pred_fine(im_feat)
                    return {'im_feat': im_feat, 'displ_feat': displ_feat}
                im_feat = self._pred_fine(im_feat)
                return im_feat
            
            else:
                raise NotImplementedError(self._temp_arch)
        

        def update_pred_head(self, num_classes = [1, 1]):
            self._pred_fine = FC2Layers(self._feat_dim, num_classes)
            self._pred_fine = self._pred_fine.cuda()
            self._double_head = True

        def print_stats(self):
            print('Model params:',
                sum(p.numel() for p in self.parameters()))
            print('  CNN features:',
                sum(p.numel() for p in self._features.parameters()))
            print('  Temporal:',
                sum(p.numel() for p in self._temp_fine.parameters()))
            print('  Head:',
                sum(p.numel() for p in self._pred_fine.parameters()))

    def __init__(self, device='cuda', args=None):
        self.device = device
        self._model = TDEEDModel.Impl(args=args)
        self._model.print_stats()
        self._args = args

        self._model.to(device)
        self._num_classes = args['num_classes']+ 1


    def epoch(self, loader, optimizer=None, scaler=None, lr_scheduler=None,
              acc_grad_iter=1, fg_weight=5):
        if optimizer is None:
            self._model.eval()
        else:
            optimizer.zero_grad()
            self._model.train()

        ce_kwargs = {}
        if fg_weight != 1:
            ce_kwargs['weight'] = torch.FloatTensor(
                [1] + [fg_weight] * (self._num_classes - 1)).to(self.device)

        epoch_loss = 0.
        with torch.no_grad() if optimizer is None else nullcontext():
            for batch_idx, batch in enumerate(tqdm(loader)):
                frame = loader.dataset.load_frame_gpu(batch, self.device)
                label = batch['label'].to(self.device)

                # Depends on whether mixup is used
                label = label.flatten() if len(label.shape) == 2 \
                    else label.view(-1, label.shape[-1])

                with torch.cuda.amp.autocast():
                    pred = self._model(frame)

                    loss = 0.
                    if len(pred.shape) == 3:
                        pred = pred.unsqueeze(0)

                    for i in range(pred.shape[0]):
                        loss += F.cross_entropy(
                            pred[i].reshape(-1, self._num_classes), label,
                            **ce_kwargs)

                if optimizer is not None:
                    step(optimizer, scaler, loss / acc_grad_iter,
                         lr_scheduler=lr_scheduler,
                         backward_only=(batch_idx + 1) % acc_grad_iter != 0)

                epoch_loss += loss.detach().item()

        return epoch_loss / len(loader)     # Avg loss


    def predict(self, seq, use_amp=True):
        
        if not isinstance(seq, torch.Tensor):
            seq = torch.FloatTensor(seq)
        if len(seq.shape) == 4: # (L, C, H, W)
            seq = seq.unsqueeze(0)
        if seq.device != self.device:
            seq = seq.to(self.device)
        seq = seq.float()

        self._model.eval()
        with torch.no_grad():
            with torch.cuda.amp.autocast() if use_amp else nullcontext():
                pred = self._model(seq)
            if isinstance(pred, dict):
                predD = pred['displ_feat']
                pred = pred['im_feat']
                if isinstance(pred, list):
                    pred = pred[0]
                if isinstance(predD, list):
                    predD = predD[0]
                if self._model._double_head:
                    pred = process_double_head(pred, predD, num_classes = self._args.num_classes+1)
                else:
                    pred = process_prediction(pred, predD)
                pred_cls = torch.argmax(pred, axis=2)
                return pred_cls.cpu().numpy(), pred.cpu().numpy()
            if isinstance(pred, tuple):
                pred = pred[0]
            if len(pred.shape) > 3:
                pred = pred[-1]
            else:
                pred = torch.softmax(pred, axis=2)

            pred_cls = torch.argmax(pred, axis=2)
            return pred_cls.cpu().numpy(), pred.cpu().numpy()
        
def update_labels_2heads(labels, datasets, num_classes1 = 1):
    for i in range(len(datasets)):
        if datasets[i] == 2:
            labels[i] = labels[i] + num_classes1 + 1

    return labels





if __name__ == '__main__':
    import json
    model_config_path = 'configs/model_configs/tdeed/tdeed_res18.json'
    with open(model_config_path, 'r') as f:
        model_config = json.load(f)
    device = 'cpu'
    model = TDEEDModel(device=device, args=model_config)
    random_input = torch.randn(1, 100, 3, 224, 224)
    output = model._model(random_input)
    print('Output shape:', output.shape)