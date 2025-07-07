import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from tqdm import tqdm

import torchvision.models as tv_models
from torchvision.models import ResNet18_Weights, ResNet50_Weights

from .common import step, BaseRGBModel
from models.shift import make_temporal_shift
from .modules import FCPrediction, GRUPrediction, ObjectFusion
from contextlib import nullcontext

# GLIP
GLIP_DIM = 256
MAX_OBJ = 50


class UGLFModel(BaseRGBModel):

    class Impl(nn.Module):

        def __init__(self, args, alpha, gamma):
            super().__init__()
            self._alpha = alpha
            self._gamma = gamma
            self.num_classes = args['num_classes']
            self._glip_feature = args['glip_feature']
            self._clip_len = args['num_frames_clip']

            base_model = args['base_model']

            if base_model in ['regnety_002', 'regnety_008', 'convnext_tiny']:
                features = timm.create_model(base_model, pretrained=True)
                feat_dim = features.head.fc.in_features
                features.head.fc = nn.Identity()

            elif base_model in ['resnet18', 'resnet50']:
                if base_model == 'resnet18':
                    features = tv_models.resnet18(weights=ResNet18_Weights.DEFAULT)
                elif base_model == 'resnet50':
                    features = tv_models.resnet50(weights=ResNet50_Weights.DEFAULT)
                feat_dim = features.fc.in_features
                features.fc = nn.Identity()

            else:
                raise ValueError(f"Unsupported base model: {base_model}")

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
            self._feat_dim = feat_dim
            hidden_dim = feat_dim
            print("Environment feature dim:", feat_dim)

            gru_layers = args['gru_layers']
            if gru_layers == 0:
                self._pred_fine = FCPrediction(feat_dim, self.num_classes)
            else:
                self._pred_fine = GRUPrediction(
                    feat_dim, self.num_classes, hidden_dim,
                    num_layers=gru_layers)
            
            # Object fusion for GLIP
            if (self._glip_feature):
                self._fuse = ObjectFusion(
                    feat_dim, GLIP_DIM, 
                    hidden_dim=feat_dim, 
                    num_encoders=1, heads=8,
                    max_obj=MAX_OBJ)

        # Forward the input batch
        # x feature size: batch x frames x channel x height x width
        # glip feature size: batch x frames x max_object x feat_dim
        # glip mask size: batch x frames x max_object
        def forward(self, x, glip_feat=None, glip_mask=None):
            batch_size, true_clip_len, channels, height, width = x.shape

            clip_len = true_clip_len
            if self._require_clip_len > 0:
                # TSM module requires clip len to be known
                assert true_clip_len <= self._require_clip_len, \
                    'Expected {}, got {}'.format(
                        self._require_clip_len, true_clip_len)
                if true_clip_len < self._require_clip_len:
                    x = F.pad(
                        x, (0,) * 7 + (self._require_clip_len - true_clip_len,))
                    clip_len = self._require_clip_len

            # Environment feature
            # Feature size: batch x frames x feat_dim
            env_feat = self._features(
                x.view(-1, channels, height, width)
            ).reshape(batch_size, clip_len, self._feat_dim)

            # Undo padding
            if true_clip_len != clip_len:
                env_feat = env_feat[:, :true_clip_len, :]

            projected_feat = env_feat
            if (self._glip_feature):
                projected_feat = self._fuse(env_feat, glip_feat, glip_mask)

            output = self._pred_fine(projected_feat)
            return output

        def print_stats(self):
            print('Model params:',
                sum(p.numel() for p in self.parameters()))
            print('  CNN features:',
                sum(p.numel() for p in self._features.parameters()))
            print('  Temporal:',
                sum(p.numel() for p in self._pred_fine.parameters()))

    def __init__(self, model_config, device='cuda', multi_gpu=False, alpha=0.25, gamma=2.0):
        self.device = device
        self._multi_gpu = multi_gpu
        self._glip_feature = model_config['glip_feature']
        self._alpha = alpha
        self._gamma = gamma
        self._model = UGLFModel.Impl(model_config, alpha=alpha, gamma=gamma)
        self._model.print_stats()

        if multi_gpu:
            self._model = nn.DataParallel(self._model)

        self._model.to(device)
        self._num_classes = model_config['num_classes']


    def is_glip(self):
        return self._glip_feature

    def epoch(self, loader, optimizer=None, scaler=None, lr_scheduler=None,
              acc_grad_iter=1, fg_weight=5):
        if optimizer is None:
            self._model.eval()
        else:
            optimizer.zero_grad()
            self._model.train()

        loss_kwargs = {}
        if (fg_weight != 1):
            loss_kwargs['weight'] = torch.FloatTensor(
                [1] + [fg_weight] * (self._num_classes - 1)).to(self.device)

        epoch_loss = 0.
        with torch.no_grad() if optimizer is None else nullcontext():
            for batch_idx, batch in enumerate(tqdm(loader)):
                frame = loader.dataset.load_frame_gpu(batch, self.device)
                label = batch['label'].to(self.device)

                if (self._glip_feature):
                    glip_feat = batch['glip_feature']   # Batch x Frames x Max_objects x Feat_dim
                    glip_mask = batch['glip_mask']      # Batch x Frames x Max_objects
                else:
                    glip_feat = None
                    glip_mask = None

                # Depends on whether mixup/one-hot is used
                label = label.flatten() if len(label.shape) == 2 \
                    else label.view(-1, label.shape[-1])

                with torch.autocast(device_type='cuda'):
                    pred = self._model(frame, glip_feat, glip_mask)

                    loss = 0.
                    if len(pred.shape) == 3:
                        pred = pred.unsqueeze(0)

                    for i in range(pred.shape[0]):
                        input = pred[i].reshape(-1, self._num_classes)

                        loss += F.cross_entropy(
                            input, 
                            label,
                            **loss_kwargs)

                if optimizer is not None:
                    step(optimizer, scaler, loss / acc_grad_iter,
                         lr_scheduler=lr_scheduler,
                         backward_only=(batch_idx + 1) % acc_grad_iter != 0)

                epoch_loss += loss.detach().item()

        return epoch_loss / len(loader)     # Avg loss

    def predict(self, seq, glip_feat=None, glip_mask=None, use_amp=True):
        if not isinstance(seq, torch.Tensor):
            seq = torch.FloatTensor(seq)
        if len(seq.shape) == 4: # (L, C, H, W)
            seq = seq.unsqueeze(0)
        if seq.device != self.device:
            seq = seq.to(self.device)

        self._model.eval()
        with torch.no_grad():
            with torch.autocast(device_type='cuda') if use_amp else nullcontext():
                pred = self._model(seq, glip_feat, glip_mask)
            if isinstance(pred, tuple):
                pred = pred[0]
            if len(pred.shape) > 3:
                pred = pred[-1]
            else:
                pred = torch.softmax(pred, axis=2)
            pred_cls = torch.argmax(pred, axis=2)
            return pred_cls.cpu().numpy(), pred.cpu().numpy()



if __name__ == '__main__':
    import json
    model_config_path = 'configs/model_configs/uglf_small.json'
    with open(model_config_path, 'r') as f:
        model_config = json.load(f)
    device = 'cpu'
    model = UGLFModel(model_config, device)

    dummy_input = torch.randn([8, 100, 3, 224, 224])
    output = model._model(dummy_input)
    print(output.shape)