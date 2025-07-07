import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from einops import rearrange
from .model_utils import load_pretrained_model, get_num_parameters
from .impl.cbam import CBAM
from .impl.modules import FCPrediction, GRUPrediction
from .impl.sgp import SGPBlock
from .shift import make_temporal_shift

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
   


# Visual Feature Extractor 
class VisualEncoder(nn.Module):
    def __init__(self, out_dim=768):
        super().__init__()
        # self.feature_extractor = timm.create_model('regnety_002', pretrained=True)
        self.feature_extractor = timm.create_model('regnety_008', pretrained=True)
        self.feature_dim = self.feature_extractor.head.fc.in_features
        self.feature_extractor.head.fc = nn.Identity()
        self.fc = nn.Linear(self.feature_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        

    def forward(self, x):  # x: (B, C, H, W)
        x = self.feature_extractor(x)
        x = self.fc(x)
        x = self.bn(x)
        return x  # (B, out_dim)


class AudioEncoder(nn.Module):
    def __init__(self, out_dim=768):
        super().__init__()
        # self.feature_extractor = timm.create_model('regnety_002', pretrained=True)
        self.feature_extractor = timm.create_model('regnety_002', pretrained=False)
        self.feature_dim = self.feature_extractor.head.fc.in_features
        self.feature_extractor.head.fc = nn.Identity()
        self.fc = nn.Linear(self.feature_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        

    def forward(self, x):  # x: (B, C, H, W) 
        x = self.feature_extractor(x)
        x = self.fc(x)
        x = self.bn(x)
        return x  # (B, out_dim)



class AVFusionModel(nn.Module):
    def __init__(self, embed_dim=768, proj_dim=768):
        super(AVFusionModel, self).__init__()
        self.project_dim = proj_dim
        self.visual_encoder = VisualEncoder(out_dim=embed_dim)
        replace_se_with_cbam(self.visual_encoder)
        self.audio_encoder = AudioEncoder(out_dim=embed_dim)

        # Simple fusion: concatenation + MLP
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, proj_dim)
        )

    def forward(self, video, audio):
        """
        Accepts video and audio inputs.
        
        If video and audio have shape [B, n_views, C, H, W], then the outputs will be reshaped 
        to [B, n_views, proj_dim]. Otherwise, if they are [B, C, H, W], the output is [B, proj_dim].
        """
        # Check if inputs have an extra view dimension.
        if video.dim() == 5 and audio.dim() == 5:
            # video: [B, n_views, C, H, W]
            B, n_views, C, H, W = video.shape
            # Flatten the view dimension (treat as a larger batch)
            video = video.view(B * n_views, C, H, W)
            audio = audio.view(B * n_views, C, H, W)
            
            # Compute features for each view.
            v_feat = self.visual_encoder(video)    # [B*n_views, embed_dim]
            a_feat = self.audio_encoder(audio)       # [B*n_views, embed_dim]
            
            # Fusion: concatenate and pass through MLP.
            fused = torch.cat([v_feat, a_feat], dim=1)  # [B*n_views, 2*embed_dim]
            proj = self.fusion(fused)                   # [B*n_views, proj_dim]
            output = F.normalize(proj, dim=1)           # L2 normalize each embedding
            
            # Reshape back to [B, n_views, proj_dim]
            output = output.view(B, n_views, -1)
            return output
        else:
            # Assume inputs are of shape [B, C, H, W]
            v_feat = self.visual_encoder(video)   # [B, embed_dim]
            a_feat = self.audio_encoder(audio)      # [B, embed_dim]
            fused = torch.cat([v_feat, a_feat], dim=1)  # [B, 2*embed_dim]
            proj = self.fusion(fused)                   # [B, proj_dim]
            output = F.normalize(proj, dim=1)           # [B, proj_dim]
            return output


class VideoSupConPES(nn.Module):
    def __init__(self, mode='PES', backbone_arch='regnety_008', proj_dim=512, num_classes=7, num_clips=100, freeze_encoder=False):
        super().__init__()
        assert mode in ('PES', 'SupConLoss'), \
            f"mode must be 'PES' or 'SupConLoss', got {mode!r}"
        self.mode = mode
        if backbone_arch == 'regnety_002':
            self.feature_extractor = timm.create_model('regnety_002', pretrained=True)
        elif backbone_arch == 'regnety_008':
            self.feature_extractor = timm.create_model('regnety_008', pretrained=True)
        replace_se_with_cbam(self.feature_extractor)
        self.feature_dim = self.feature_extractor.head.fc.in_features
        self.feature_extractor.head.fc = nn.Identity()

        self.proj = nn.Sequential(
            nn.Linear(self.feature_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )
        if mode == 'PES':
            self.hidden_dim = self.feature_dim
            self.sgp = SGPBlock(
                self.feature_dim, kernel_size=3, k=[1, 2, 3], group=1,
                n_hidden=self.hidden_dim, act_layer=nn.GELU,
                init_conv_vars=0.1, mode='normal', layer_num=3)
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

    def _encode(self, x):
        # x: [B, N, C, H, W]
        B, N, C, H, W = x.shape
        x = x.view(B*N, C, H, W)
        x = self.feature_extractor(x)            # → [B*N, D]
        return x
    
    def forward(self, x):
        if self.mode == 'SupConLoss':
            batch, n_views, C, H, W = x.shape
            z = self._encode(x)              # [B*n_views, proj_dim]
            z = self.proj(z)                       # → [B*N, proj_dim]
            z = z.view(batch, n_views, -1)          # [B, n_views, proj_dim]
            z = F.normalize(z, dim=-1)          # L2 normalize each embedding
            return z
        elif self.mode == 'PES':
            batch, num_frames, C, H, W = x.shape
            feats = self._encode(x)              # [B*num_frames, D] or [B*T, C]
            feats = feats.view(batch, num_frames, -1)          # [B, num_frames, D]
            feats = self.sgp(feats)                  
            return self.prediction(feats)  

    

class PESModel(nn.Module):
    def __init__(self, num_classes=7, num_clips=100, mode=None):
        super().__init__()
        self.feature_extractor = timm.create_model('regnety_008', pretrained=True)
        replace_se_with_cbam(self.feature_extractor)
        self.feature_dim = self.feature_extractor.head.fc.in_features
        self.feature_extractor.head.fc = nn.Identity()

        if mode is not None:
            make_temporal_shift(self.feature_extractor, num_clips, mode=mode)

        self.sgp = SGPBlock(
            self.feature_dim, kernel_size=3, k=[1, 2, 3], group=1,
            n_hidden=self.feature_dim, act_layer=nn.GELU,
            init_conv_vars=0.1, mode='normal', layer_num=3)
        self.prediction = GRUPrediction(
            self.feature_dim, num_classes, self.feature_dim, num_layers=1)
    
    def forward(self, x):
        # x: [B, N, C, H, W]
        batch, num_frames, C, H, W = x.shape
        x = x.view(batch*num_frames, C, H, W)
        feats = self.feature_extractor(x)           # [B*num_frames, D] or [B*T, C]
        feats = feats.view(batch, num_frames, -1)          # [B, num_frames, D]
        feats = self.sgp(feats)                  
        return self.prediction(feats)



def create_load_fusion_model(pretrained_path):
    model = AVFusionModel()
    model = load_pretrained_model(model, pretrained_path, None)
    return model


if __name__ == '__main__':
    batch_data = torch.randn([8, 2, 3, 224, 224])
    # model = PESModel(num_classes=7, num_clips=100)
    model = VideoSupConPES(mode='SupConLoss', num_clips=100, backbone_arch='regnety_008')
    parameters = get_num_parameters(model)
    print(f"Number of parameters: {parameters}")
    output = model(batch_data)
    print(output.shape) # Should be [8, 2, 768]
    # batch_data = torch.randn([8, 100, 77])
    # print(batch_data[0, :, 0].shape)

   

