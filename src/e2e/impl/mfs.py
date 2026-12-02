import torch
from torch import nn


class MFS(nn.Module):
    """Multi-Focus Temporal Shifting: gated shifts at several dilations with
    multi-head spatial attention."""

    def __init__(self, fPlane, num_segments=3, dilations=[1, 2], num_heads=4):
        """
        fPlane: number of input channels
        num_segments: number of frames
        dilations: list of dilation values, e.g., [1, 2, 4]
        num_heads: number of spatial attention heads
        """
        super(MFS, self).__init__()
        self.fPlane = fPlane
        self.num_segments = num_segments
        self.dilations = dilations
        self.num_heads = num_heads

        self.spatial_attention = nn.Sequential(
            nn.Conv2d(in_channels=fPlane, out_channels=num_heads, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Sigmoid()
        )

        self.gates = nn.ModuleList()
        for d in dilations:
            padding = (d, 1, 1)
            self.gates.append(
                nn.Conv3d(fPlane, 2, (3, 3, 3), stride=1, padding=padding, groups=2, dilation=(d, 1, 1))
            )

        self.tanh = nn.Tanh()
        self.bn = nn.BatchNorm3d(fPlane)
        self.relu = nn.ReLU()

        self.alpha = nn.Parameter(torch.ones(len(dilations)))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.constant_(m.weight, 0)  # zero init so gates start neutral
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def lshift_zeroPad(self, x, shift):
        assert shift > 0
        out = torch.roll(x, shifts=-shift, dims=2)
        out[:, :, -shift:] = 0
        return out

    def rshift_zeroPad(self, x, shift):
        assert shift > 0
        out = torch.roll(x, shifts=shift, dims=2)
        out[:, :, :shift] = 0
        return out

    def _fuse(self, x, gate_conv, shift_amount):
        batchSize = x.size(0)
        shape = x.size(1), x.size(3), x.size(4)

        gate = self.tanh(gate_conv(x))
        gate_group1 = gate[:, 0].unsqueeze(1)
        gate_group2 = gate[:, 1].unsqueeze(1)

        x_group1 = x[:, :self.fPlane // 2]
        x_group2 = x[:, self.fPlane // 2:]

        y_group1 = gate_group1 * x_group1
        y_group2 = gate_group2 * x_group2

        r_group1 = x_group1 - y_group1
        r_group2 = x_group2 - y_group2

        y_group1 = self.lshift_zeroPad(y_group1, shift_amount) + r_group1
        y_group2 = self.rshift_zeroPad(y_group2, shift_amount) + r_group2

        y_group1 = y_group1.view(batchSize, 2, self.fPlane // 4, self.num_segments, *shape[1:]).permute(0, 2, 1, 3, 4, 5)
        y_group2 = y_group2.view(batchSize, 2, self.fPlane // 4, self.num_segments, *shape[1:]).permute(0, 2, 1, 3, 4, 5)

        y = torch.cat((y_group1.contiguous().view(batchSize, self.fPlane // 2, self.num_segments, *shape[1:]),
                       y_group2.contiguous().view(batchSize, self.fPlane // 2, self.num_segments, *shape[1:])), dim=1)

        return y.permute(0, 2, 1, 3, 4).contiguous().view(batchSize * self.num_segments, *shape)

    def forward(self, x):
        batchSize = x.size(0) // self.num_segments
        shape = x.size(1), x.size(2), x.size(3)
        assert shape[0] == self.fPlane

        x_split = torch.chunk(x, self.num_heads, dim=1)
        spatial_attn = self.spatial_attention(x)
        attn_applied = [
            x_split[i] * spatial_attn[:, i:i + 1]
            for i in range(self.num_heads)
        ]
        x = torch.cat(attn_applied, dim=1)

        x = x.view(batchSize, self.num_segments, *shape).permute(0, 2, 1, 3, 4).contiguous()
        x_bn = self.bn(x)
        x_bn_relu = self.relu(x_bn)

        fused_outputs = []
        for gate_conv, dilation in zip(self.gates, self.dilations):
            fused = self._fuse(x_bn_relu, gate_conv, shift_amount=dilation)
            fused_outputs.append(fused)

        fused_outputs = torch.stack(fused_outputs, dim=0)
        y = (self.alpha.view(-1, 1, 1, 1, 1) * fused_outputs).sum(dim=0)

        return y
