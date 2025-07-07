import torch
import torch.nn as nn
from .scl_model import create_load_fusion_model
import timm
import torchvision
import torch.nn.functional as F


class Bottleneck1Dv2(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        mid_channels = out_channels // 4

        self.bn1 = nn.BatchNorm1d(in_channels)
        self.conv1 = nn.Conv1d(in_channels, mid_channels, kernel_size=1, bias=False)

        self.bn2 = nn.BatchNorm1d(mid_channels)
        self.conv2 = nn.Conv1d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)

        self.bn3 = nn.BatchNorm1d(mid_channels)
        self.conv3 = nn.Conv1d(mid_channels, out_channels, kernel_size=1, bias=False)

        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        out = self.bn1(x)
        out = self.relu(out)
        out = self.conv1(out)

        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)

        out = self.bn3(out)
        out = self.relu(out)
        out = self.conv3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return out



class UNet1D_ResNetV2(nn.Module):
    def __init__(self, in_channels=1, base_channels=64):
        super().__init__()

        # Encoder
        self.enc1 = Bottleneck1Dv2(in_channels, base_channels)
        self.enc2 = Bottleneck1Dv2(base_channels, base_channels * 2, stride=2,
                                   downsample=self._downsample(base_channels, base_channels * 2, stride=2))
        self.enc3 = Bottleneck1Dv2(base_channels * 2, base_channels * 4, stride=2,
                                   downsample=self._downsample(base_channels * 2, base_channels * 4, stride=2))

        # Bottleneck
        self.bottleneck = Bottleneck1Dv2(base_channels * 4, base_channels * 8, stride=2,
                                         downsample=self._downsample(base_channels * 4, base_channels * 8, stride=2))

        # Decoder
        self.up3 = self._upsample(base_channels * 8, base_channels * 4)
        self.dec3 = Bottleneck1Dv2(
            in_channels=base_channels * 8, 
            out_channels=base_channels * 4,
            downsample=self._downsample(base_channels * 8, base_channels * 4)
        )

        self.up2 = self._upsample(base_channels * 4, base_channels * 2)
        self.dec2 = Bottleneck1Dv2(
            in_channels=base_channels * 4,
            out_channels=base_channels * 2,
            downsample=self._downsample(base_channels * 4, base_channels * 2)
        )

        self.up1 = self._upsample(base_channels * 2, base_channels)
        self.dec1 = Bottleneck1Dv2(
            in_channels=base_channels * 2,
            out_channels=base_channels,
            downsample=self._downsample(base_channels * 2, base_channels)
        )


    def _downsample(self, in_ch, out_ch, stride=1):
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm1d(out_ch)
        )

    def _upsample(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode='linear', align_corners=True),
            nn.Conv1d(in_ch, out_ch, kernel_size=1)
        )

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        # Bottleneck
        b = self.bottleneck(e3)

        # Decoder
        d3 = self.up3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return d1


class TemporalTransformer(nn.Module):
    def __init__(self, in_channels, num_layers=4, num_heads=8, dim_feedforward=512, dropout=0.1):
        super().__init__()

        # Project input [B, C, T] to [B, T, C]
        self.input_proj = nn.Conv1d(in_channels, in_channels, kernel_size=1)

        # Positional Encoding (learnable)
        self.pos_embedding = nn.Parameter(torch.randn(1, 512, in_channels))  # assume max length 512 for now

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=in_channels,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True  # important to make input [B, T, C]
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output projection (optional)
        self.output_proj = nn.Conv1d(in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        # x: [B, C, T]
        B, C, T = x.shape

        x = self.input_proj(x)         # [B, C, T]
        x = x.permute(0, 2, 1)          # [B, T, C]

        # Add position embedding
        pos_emb = self.pos_embedding[:, :T, :]  # crop to sequence length
        x = x + pos_emb

        x = self.transformer_encoder(x)  # [B, T, C]

        x = x.permute(0, 2, 1)           # [B, C, T]
        x = self.output_proj(x)

        return x

class DenslyModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        # self.feature_extractor = create_load_fusion_model()
        # self.feature_extractor.eval()
        if args.feature_extractor == 'resnet':
            self.feature_extractor = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
            self.feature_extractor.fc = nn.Identity()  # ✅ removes final classification layer
            self.feature_dim = 512
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        self.num_classes = args.num_classes

        self.mlp = nn.Sequential(
            nn.Conv1d(self.feature_dim, 256, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(256, 64, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
        )

        if args.trunk == 'transformer':
            self.trunk = TemporalTransformer(in_channels=64, num_layers=4, num_heads=8, dim_feedforward=512, dropout=0.1)
        elif args.trunk == 'unet':
            self.trunk = UNet1D_ResNetV2(in_channels=64, base_channels=64)

        self.confidence_head = nn.Conv1d(64, self.num_classes, kernel_size=1)
        self.temporal_head = nn.Conv1d(64, 1, kernel_size=1)
        

    
    def forward(self, x): # x: (batch_size, num_clips, channels, height, width)
        # Reshape the input tensor to match the expected input shape of the feature extractor
        batch_size, num_clips, channels, height, width = x.shape
        x = x.view(-1, channels, height, width)
        # Extract features using the feature extractor
        x = self.feature_extractor(x)
        # Reshape the features back to the original batch size and number of clips
        x = x.view(batch_size, num_clips, self.feature_dim)
        # Permute the dimensions to match the expected input shape of the MLP
        x = x.permute(0, 2, 1) # (batch_size, feature_dim, num_clips)
        x = self.mlp(x)
        x = self.trunk(x)
        x_confidence = self.confidence_head(x)
        # x_temporal = self.temporal_head(x)
        
        return x_confidence

    def predict(self, x):
        pass



if __name__ == "__main__":
    from argparse import Namespace
    args = Namespace()
    args.num_classes = 10
    args.feature_extractor = 'resnet'
    args.trunk = 'transformer'
    model = DenslyModel(args)
    x = torch.randn(1, 112, 3, 224, 224) # Example input tensor
    output = model(x)
    print(output.shape)  # Should print the shape of the output tensor
