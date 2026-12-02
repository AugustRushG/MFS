import torch
import torchvision
import torch.nn as nn
import timm
import math
from .impl.tsm import TemporalShift
from .impl.gsm import _GSM, HGSM
from .impl.gsf import _GSF, HGSF
from .impl.mfs import MFS

# Multi-scale modules, which need `dilations` (and `num_heads` for MFS)
MULTI_SCALE_MODES = ('hgsm', 'hgsf', 'mfs')

# Names used in the configs of previously released checkpoints
MODE_ALIASES = {'hagsm': 'mfs'}


def _get_in_channels(net):
    if isinstance(net, torchvision.models.resnet.BasicBlock):
        return net.conv1.in_channels
    if isinstance(net, torchvision.ops.misc.ConvNormActivation):
        return net[0].in_channels
    if isinstance(net, timm.layers.conv_bn_act.ConvBnAct):
        return net.conv.in_channels
    if isinstance(net, nn.Conv2d):
        return net.in_channels
    raise NotImplementedError(type(net))


class GatedShift(nn.Module):
    """Apply a gated shift module to the first 1/n_div channels, then `net`."""

    def __init__(self, net, n_segment, n_div, mode, dilations=None,
                 num_heads=None):
        super().__init__()
        channels = _get_in_channels(net)
        self.fold_dim = math.ceil(channels // n_div / 4) * 4

        if mode == 'gsm':
            self.gs = _GSM(self.fold_dim, n_segment)
        elif mode == 'gsf':
            self.gs = _GSF(self.fold_dim, n_segment, 100)
        elif mode == 'hgsm':
            self.gs = HGSM(self.fold_dim, n_segment, dilations=dilations)
        elif mode == 'hgsf':
            self.gs = HGSF(self.fold_dim, n_segment, dilations=dilations)
        elif mode == 'mfs':
            self.gs = MFS(self.fold_dim, n_segment, dilations=dilations,
                          num_heads=num_heads)
        else:
            raise ValueError('Unknown gated shift mode: {}'.format(mode))

        info = '=> Using {}, fold dim: {} / {}'.format(
            mode.upper(), self.fold_dim, channels)
        if mode in MULTI_SCALE_MODES:
            info += ', dilations: {}'.format(dilations)
        if mode == 'mfs':
            info += ', heads: {}'.format(num_heads)
        print(info, flush=True)

        self.net = net
        self.n_segment = n_segment

    def forward(self, x):
        y = torch.zeros_like(x)
        y[:, :self.fold_dim, :, :] = self.gs(x[:, :self.fold_dim, :, :])
        y[:, self.fold_dim:, :, :] = x[:, self.fold_dim:, :, :]
        return self.net(y)


def make_temporal_shift(net, clip_len, mode, configs=None):
    mode = MODE_ALIASES.get(mode, mode)
    if mode not in ('tsm', 'gsm', 'gsf', *MULTI_SCALE_MODES):
        raise ValueError('Unknown temporal shift mode: {}'.format(mode))

    def _build_shift(net):
        if mode == 'tsm':
            return TemporalShift(net, n_segment=clip_len, n_div=8)
        kwargs = {}
        if mode in MULTI_SCALE_MODES:
            kwargs['dilations'] = configs['dilations']
            if mode == 'mfs':
                kwargs['num_heads'] = configs['num_heads']
        return GatedShift(net, n_segment=clip_len, n_div=4, mode=mode, **kwargs)

    if isinstance(net, torchvision.models.ResNet):
        n_round = 1
        if len(list(net.layer3.children())) >= 23:
            n_round = 2
            print('=> Using n_round {} to insert temporal shift'.format(n_round))

        def make_block_temporal(stage):
            blocks = list(stage.children())
            print('=> Processing stage with {} blocks residual'.format(len(blocks)))
            for i, b in enumerate(blocks):
                if i % n_round == 0:
                    blocks[i].conv1 = _build_shift(b.conv1)
            return nn.Sequential(*blocks)

        net.layer1 = make_block_temporal(net.layer1)
        net.layer2 = make_block_temporal(net.layer2)
        net.layer3 = make_block_temporal(net.layer3)
        net.layer4 = make_block_temporal(net.layer4)

    elif isinstance(net, timm.models.regnet.RegNet):
        n_round = 1

        def make_block_temporal(stage):
            blocks = list(stage.children())
            print('=> Processing stage with {} blocks residual'.format(
                len(blocks)))
            for i, b in enumerate(blocks):
                if i % n_round == 0:
                    blocks[i].conv1 = _build_shift(b.conv1)

        make_block_temporal(net.s1)
        make_block_temporal(net.s2)
        make_block_temporal(net.s3)
        make_block_temporal(net.s4)
    

    elif isinstance(net, timm.models.convnext.ConvNeXt):
        n_round = 1

        def make_block_temporal(stage):
            blocks = list(stage.blocks)
            print('=> Processing stage with {} blocks residual'.format(
                len(blocks)))

            for i, b in enumerate(blocks):
                if i % n_round == 0:
                    blocks[i].conv_dw = _build_shift(b.conv_dw)
            return nn.Sequential(*blocks)

        make_block_temporal(net.stages[0])
        make_block_temporal(net.stages[1])
        make_block_temporal(net.stages[2])
        make_block_temporal(net.stages[3])

    else:
        raise NotImplementedError('Unsupported architecture')
