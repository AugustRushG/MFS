import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from einops import rearrange
from .model_utils import load_pretrained_model, get_num_parameters
from .impl.cbam import CBAM
from .impl.modules import FCPrediction, GRUPrediction, TransformerPrediction, PositionalEncoding, Adapter
from .impl.sgp import SGPBlock
from .shift import make_temporal_shift


class AttentionPool1D(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.attn = nn.Linear(feature_dim, 1)

    def forward(self, x):
        # x: [B, T, D]
        attn_scores = self.attn(x)              # [B, T, 1]
        attn_weights = torch.softmax(attn_scores, dim=1)  # [B, T, 1]
        pooled = (x * attn_weights).sum(dim=1)  # [B, D]
        return pooled

def replace_se_with_cbam(model):
    """Replaces all SE modules with CBAM in RegNetY, printing out each replacement."""
    for stage_num in range(4):  # stages s1, s2, s3, s4
        stage_name = f's{stage_num+1}'
        stage = getattr(model, stage_name)
        for block_idx, block in enumerate(stage.children()):
            if hasattr(block, 'se'):
                # get the original number of channels from the SE block
                se = block.se
                orig_channels = se.fc1.in_channels # or .in_channels depending on your SE implementation

                print(f"Stage {stage_name}, block {block_idx}: "
                      f"SE(in_channels={orig_channels}) → CBAM")

                # replace with CBAM
                block.se = CBAM(channels=orig_channels, r=16)  # or r=16 if your CBAM takes r

    return model

class TempVideoSupConPES(nn.Module):
    def __init__(self, mode='PES', backbone_arch='regnety_008', proj_dim=512, num_classes=7, num_clips_supcon=3, freeze_encoder=False):
        super().__init__()
        assert mode in ('PES', 'SupConLoss'), \
            f"mode must be 'PES' or 'SupConLoss', got {mode!r}"
        self.mode = mode
        self.middle_frame = num_clips_supcon // 2
        self.num_clips_supcon = num_clips_supcon
        if backbone_arch == 'regnety_002':
            self.feature_extractor = timm.create_model('regnety_002', pretrained=True)
        elif backbone_arch == 'regnety_008':
            self.feature_extractor = timm.create_model('regnety_008', pretrained=True)
        replace_se_with_cbam(self.feature_extractor)
        make_temporal_shift(self.feature_extractor, num_clips_supcon, mode='gsm')
        self.feature_dim = self.feature_extractor.head.fc.in_features
        self.feature_extractor.head.fc = nn.Identity()
        # self.pool = nn.AdaptiveAvgPool1d(1)
        self.pool = nn.AdaptiveMaxPool1d(1)

        self.proj = nn.Sequential(
            nn.Linear(self.feature_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )
        if mode == 'PES':
            self.hidden_dim = self.feature_dim
            self.dropout = nn.Dropout()
            # self.sgp = SGPBlock(
            #     self.feature_dim, kernel_size=3, k=[1, 1.5, 2.0], group=1,
            #     n_hidden=self.hidden_dim, act_layer=nn.GELU,
            #     init_conv_vars=0.1, mode='normal', layer_num=3)
            # self.predction = FCPrediction(
            #     self.feature_dim, num_classes)
            # self.adapter = Adapter(self.feature_dim)
            # self.positional_encoding = PositionalEncoding(
            #     self.feature_dim, max_len=50)
            # self.prediction = TransformerPrediction(
            #     self.feature_dim, num_classes, num_heads=8, num_layers=1)
            self.prediction = GRUPrediction(
                self.feature_dim, num_classes, self.hidden_dim, num_layers=1)
        
        if freeze_encoder:
            self._freeze_encoder()
            print("Encoder is frozen")
    
    def _freeze_encoder(self):
        """Freeze the feature extractor and projection head."""
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        for param in self.proj.parameters():
            param.requires_grad = False
        print("Encoder and projection head are frozen")
    
    def _unfreeze_encoder(self):
        """Unfreeze the feature extractor."""
        for param in self.feature_extractor.parameters():
            param.requires_grad = True
        print("Encoder and projection head are unfrozen")

    def _extract_center_frame_features(self, x):
        """
        Args:
            x: Tensor [B, 100, C, H, W]
        Returns:
            clips: Tensor [B*100, T, C, H, W]
        """
        window_size=self.num_clips_supcon
        B, T, C, H, W = x.shape
        k = window_size // 2

        x_padded = torch.cat([
            x[:, :1].repeat(1, k, 1, 1, 1),   # replicate first frame k times
            x,                                # original
            x[:, -1:].repeat(1, k, 1, 1, 1)   # replicate last frame k times
        ], dim=1)  # concatenate along time dim (dim=1)

        # Extract all T-frame windows centered on each frame in the original sequence
        clips = []
        for t in range(T):
            clip = x_padded[:, t:t+window_size]  # [B, T, C, H, W]
            clips.append(clip)

        clips = torch.stack(clips, dim=1)  # [B, 100, T, C, H, W]
        clips = clips.view(-1, window_size, C, H, W)  # [B*100, T, C, H, W]

        return clips

    def _encode_clip(self, x):
        # x: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        K = T//2
        x = x.view(B*T, C, H, W)
        x = self.feature_extractor(x)            # → [B*T, D]
        x = x.view(B, T, -1)          # [B, T, proj_dim]
        x = self.pool(x.transpose(1, 2)).squeeze(-1) # [B, proj_dim]
        return x
    
    def forward(self, x):
        if self.mode == 'SupConLoss':
            batch, N, T, C, H, W = x.shape          #[Batch, Number of Views, T, C, H ,W]
            x = x.view(batch*N, T, C, H, W)            #[B*N, T, C, H, W]
            z = self._encode_clip(x)                # [B*N, proj_dim]
            z = self.proj(z)                        # → [B*N, proj_dim]
            z = z.view(batch, N, -1)                # [B, N, proj_dim]
            z = F.normalize(z, dim=-1)              # L2 normalize each embedding
            return z 
        
        elif self.mode == 'PES':
            batch, num_frames, C, H, W = x.shape

            clips = self._extract_center_frame_features(x)  # [B*T, W, C, H, W]
            feats = self._encode_clip(clips)              # [B*T, D]
            feats = feats.view(batch, num_frames, -1)          # [B, num_frames, D]

            # feats = self.sgp(feats)           # [B, num_frames, D]  
            # feats = self.dropout(feats)

            # feats = self.adapter(feats)         # [B, num_frames, D]
            # feats = self.positional_encoding(feats)

            result = self.prediction(feats)         # [B, num_frames, num_classes]   

            return result
        
