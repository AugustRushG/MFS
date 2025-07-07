"""
File containing the main model.
"""

#Standard imports
import torch
import torch.nn as nn
import timm
import torchvision.transforms as T
from contextlib import nullcontext
from tqdm import tqdm
import random
import torch.nn.functional as F
import math

from .impl.tdeed_module import EDSGPMIXERLayers, FCLayers, FC2Layers, step, process_prediction, process_double_head, process_labels
from .shift import make_temporal_shift

class TDEEDModel(nn.Module):
    def __init__(self, num_classes, num_clips=100):
        super().__init__()
        self.num_clips = num_clips
        self.num_classes = num_classes
        self._radi_displacement = 0

        self.feature_extractor = timm.create_model('regnety_002', pretrained=True)
        # self.feature_extractor = timm.create_model('regnety_008', pretrained=True)
        self.feature_dim = self.feature_extractor.head.fc.in_features
        self.feature_extractor.head.fc = nn.Identity()

        # Add Temporal Shift Modules
        make_temporal_shift(self.feature_extractor, num_clips, mode = 'gsf')

        self.temp_enc = nn.Parameter(torch.normal(mean = 0, std = 1 / self.num_clips, size = (self.num_clips, self.feature_dim)))

        self._temp_fine = EDSGPMIXERLayers(self.feature_dim, self.num_clips, num_layers=3, ks = 11, k = 2, concat = True)
        self._pred_fine = FCLayers(self.feature_dim, self.num_classes)
        self._pred_displ = FCLayers(self.feature_dim, 1)
    
    def forward(self, x):
        batch_size, true_clip_len, channels, height, width = x.shape
        x = x.view(-1, channels, height, width)
        im_feat = self.feature_extractor(
                x.view(-1, channels, height, width)
            ).reshape(batch_size, true_clip_len, self.feature_dim)
        im_feat = im_feat + self.temp_enc.expand(batch_size, -1, -1)

        im_feat = self._temp_fine(im_feat)
        if self._radi_displacement > 0:
            displ_feat = self._pred_displ(im_feat).squeeze(-1)
            im_feat = self._pred_fine(im_feat)
            return {'im_feat': im_feat, 'displ_feat': displ_feat}
        im_feat = self._pred_fine(im_feat)
        return im_feat
   

if __name__ == '__main__':
    batch_data = torch.randn([8, 100, 3, 224, 224])
    tdeed_model = TDEEDModel(num_classes=7)
    output = tdeed_model(batch_data)
    print(output.shape)
    # batch_data = torch.randn([8, 100, 77])
    # print(batch_data[0, :, 0].shape)
