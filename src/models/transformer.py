import torch
import torch.nn as nn
import torch.nn.functional as F
import timm  # PyTorch Image Models
import math

from .model_utils import load_pretrained_model
from .impl.gsm import TokenGSM, _GSM

class FCPrediction(nn.Module):

    def __init__(self, feat_dim, num_classes):
        super().__init__()
        self._fc_out = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        batch_size, clip_len, _ = x.shape
        return self._fc_out(x.reshape(batch_size * clip_len, -1)).view(
            batch_size, clip_len, -1)


class GRUPrediction(nn.Module):

    def __init__(self, feat_dim, num_classes, hidden_dim, num_layers=1):
        super().__init__()
        self._gru = nn.GRU(
            feat_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            bidirectional=True)
        self._fc_out = FCPrediction(2 * hidden_dim, num_classes)
        self._dropout = nn.Dropout()

    def forward(self, x):
        y, _ = self._gru(x)
        return self._fc_out(self._dropout(y))


class TransformerPrediction(nn.Module):
    def __init__(self, feat_dim, num_classes, num_heads=4, num_layers=1):
        super().__init__()
        self._transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=feat_dim, nhead=num_heads, dim_feedforward=feat_dim * 4,
                dropout=0.1, activation='relu'),
            num_layers=num_layers)
        self._fc_out = FCPrediction(feat_dim, num_classes)

    def forward(self, x): 
        # x shape: (B, T, C)
        y = self._transformer_encoder(x)
        return self._fc_out(y)

class SwinTransformer(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        # Load pre-trained Swin Transformer
        self.model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=pretrained)

        # Get feature dimension of the final output
        self.feature_dim = self.model.head.in_features
        self.model.reset_classifier(0)  # this removes the classification head


    def forward(self, x):
        # If video and audio have shape [B, n_views, C, H, W], then the outputs will be reshaped 
        # to [B, n_views, proj_dim]. Otherwise, if they are [B, C, H, W], the output is [B, proj_dim].
        if x.dim() == 5:
            batch_size, n_views, channels, height, width = x.shape
            x = x.view(-1, channels, height, width)
            x = self.model(x)     
            x = F.normalize(x, dim=1)
            x = x.view(batch_size, n_views, self.feature_dim)
        else:
            x = self.model(x)
            x = F.normalize(x, dim=1)
        
        return x
    


class TemporalShiftSwinBlock(nn.Module):
    def __init__(self, original_block, n_segment=8, shift_div=8):
        super().__init__()
        self.original_block = original_block
        self.n_segment = n_segment
        self.shift_div = shift_div

    def forward(self, x):
        B_T, C, H, W = x.shape
        x = x.view(-1, self.n_segment, C, H, W)  # [B, T, C, H, W]
        
        shift = C // self.shift_div
        
        # Split channels into 3 parts: forward, backward, unchanged
        split = [shift, shift, C - 2*shift]
        forward_part, backward_part, non_shift = torch.split(x, split, dim=2)

        # Shift operations
        forward_shift = torch.roll(forward_part, shifts=1, dims=1)  # Forward in time
        backward_shift = torch.roll(backward_part, shifts=-1, dims=1)  # Backward in time

        # Handle boundary frames (optional)
        # forward_shift[:, 0] = 0  # Zero-out first frame's "past"
        # backward_shift[:, -1] = 0  # Zero-out last frame's "future"

        # Concatenate shifted and original features
        x = torch.cat([forward_shift, backward_shift, non_shift], dim=2)
        x = x.view(B_T, C, H, W)
        
        return self.original_block(x)
    


class GateShiftModule(nn.Module):
    def __init__(self, dim, n_segment=8, shift_ratio=0.25):
        super().__init__()
        self.dim = dim
        self.n_segment = n_segment
        self.shift_ratio = shift_ratio

        self.shift_dim = int(dim * shift_ratio)
        expanded_dim = int(4 * dim / shift_ratio)

        # Gating network (lightweight)
        self.gate = nn.Sequential(
            nn.Linear(dim, 4 * dim // expanded_dim),  # Channel mixing
            nn.GELU(),
            nn.Linear(4 * dim // expanded_dim, 2 * self.shift_dim),
            nn.Sigmoid()  # Outputs [0,1] gates for left/right shifts
        )

    def forward(self, x):
        # x shape: (B*T, C, H, W)
        B_T, C, H, W = x.shape
        B = B_T // self.n_segment
        
        # Reshape to access temporal dimension
        x = x.view(B, self.n_segment, C, H, W)  # [B, T, C, H, W]
        
        # Split channels for shifting
        x_shift = x[:, :, :2*self.shift_dim]  # Channels to shift
        x_static = x[:, :, 2*self.shift_dim:]  # Non-shifted channels
        
        # Split left/right shift channels
        x_left, x_right = torch.split(x_shift, self.shift_dim, dim=2)
        
        # Apply shifts
        x_left_shift = torch.roll(x_left, shifts=-1, dims=1)  # Left shift (future)
        x_right_shift = torch.roll(x_right, shifts=1, dims=1)  # Right shift (past)
        
        # Boundary handling (optional)
        x_left_shift[:, -1] = 0  # Zero last frame's "future"
        x_right_shift[:, 0] = 0  # Zero first frame's "past"

        # Generate gates
        gate_input = x.mean(dim=[3,4])  # Global spatial average [B, T, C]
        gates = self.gate(gate_input)  # [B, T, 2*shift_dim]
        gate_left, gate_right = torch.split(gates, self.shift_dim, dim=2)
        
        # Modulate shifted features
        x_left_shift = x_left_shift * gate_left.unsqueeze(-1).unsqueeze(-1)
        x_right_shift = x_right_shift * gate_right.unsqueeze(-1).unsqueeze(-1)
        
        # Combine features
        x_out = torch.cat([
            x_left_shift + x_left,  # Residual shifted-left
            x_right_shift + x_right,  # Residual shifted-right
            x_static
        ], dim=2)
        
        return x_out.view(B_T, C, H, W)  # Back to original shape

class GSMEnhancedSwinBlock(nn.Module):
    def __init__(self, original_swin_block, n_segment=8):
        super().__init__()
        self.gsm = GateShiftModule(
            dim=original_swin_block.dim,
            n_segment=n_segment
        )
        self.swin_block = original_swin_block  # Original Swin block

    def forward(self, x):
        # timm swin block comes in shape [B*T, H, W, C]
        x = x.permute(0, 3, 1, 2)  # [B*T, C, H, W]
        x = self.gsm(x)  # Apply gate shift
        x = x.permute(0, 2, 3, 1)  # [B*T, H, W, C] 
        return self.swin_block(x)  # Process with original Swin
            
class TransE2E(nn.Module):
    def __init__(self, num_classes, num_clips=100, contrastive=False):
        super().__init__()

        if contrastive:
            self.feature_extractor = SwinTransformer(pretrained=True)
            self.feature_extractor = load_pretrained_model(self.feature_extractor, '../checkpoints/swinTransformer_tennis_tt_tta_soccer_fs(768)/swinTransformer_tennis_tt_tta_soccer_fs(768)_best.pth', None)
            print("Loaded pretrained model for contrastive learning")
        else:
            # Build feature extractor using Swin Transformer
            self.feature_extractor = SwinTransformer(pretrained=True)
            print("Loaded pretrained model for feature extraction")
        
        # for i, layer in enumerate(self.feature_extractor.model.layers):
        #     if i % 2 == 0:
        #         # self.feature_extractor.model.layers[i] = TemporalShiftSwinBlock(layer, n_segment=num_clips)
        #         self.feature_extractor.model.layers[i] = GSMEnhancedSwinBlock(layer, n_segment=num_clips)
        # print("Replaced Swin blocks with GateShiftSwinBlock")

        self.hidden_dim = self.feature_extractor.feature_dim

        self.gru = GRUPrediction(self.hidden_dim, num_classes, hidden_dim=self.hidden_dim, num_layers=1)
        # self.prediction = TransformerPrediction(self.hidden_dim, num_classes, num_heads=4, num_layers=1)

    def forward(self, x):
        batch_size, true_clip_len, channels, height, width = x.shape
        features = self.feature_extractor.forward(x)  
        features = features.reshape(batch_size, true_clip_len, self.hidden_dim)

        x = self.gru(features)
        # x = self.prediction(features)
        return x

if __name__ == "__main__":
    # Example usage
    device = torch.device("cpu")
    model = TransE2E(num_classes=7, contrastive=True)
    input_tensor = torch.randn(8, 100, 3, 224, 224)  # Batch of 8 images
    features = model(input_tensor)
    print("Feature shape:", features.shape)  # Should be [8, 100, 7]