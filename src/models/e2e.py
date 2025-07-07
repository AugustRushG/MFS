import torch
import torch.nn as nn
import timm
from einops import rearrange
from .scl_model import create_load_fusion_model
from .shift import make_temporal_shift
from .impl.cbam import CBAM
from .impl.gsm import _GSM
from .impl.modules import FCPrediction, GRUPrediction, TransformerPrediction, PositionalEncoding


def replace_se_with_cbam(model):
    """Replaces all SE modules with CBAM in RegNetY"""
    for stage_num in range(4):  # s1-s4
        stage = model.__getattr__(f's{stage_num+1}')
        for block in stage.children():
            # Get original channel dimension from SE layer
            se = block.se
            original_channels = se.fc1.in_channels  # SE's first FC layer input
            # Replace SE with CBAM
            block.se = CBAM(original_channels, r=16)
    print("Replace SE with CBAM")
    return model
   
class E2EModel(nn.Module):

    def __init__(self, configs):
        super().__init__()

        base_model = configs['base_model']
        temporal_shift_mode = configs['temporal_shift_mode']
        num_frames_clip = configs['num_frames_clip']
        cbam = configs['cbam']
        num_classes = configs['num_classes']
        gru_layers = configs['gru_layers']
      

        # build feature extractor which is regnety 
        if base_model == 'regnety_002':
            self.feature_extractor = timm.create_model('regnety_002', pretrained=True)
        elif base_model == 'regnety_008':
            self.feature_extractor = timm.create_model('regnety_008', pretrained=True)
        # Remove the classification head so the model works as a feature extractor
        self.feature_dim = self.feature_extractor.head.fc.in_features

        self.feature_extractor.head.fc = nn.Identity()

        if temporal_shift_mode is not None:
            if temporal_shift_mode == 'gsm' or temporal_shift_mode == 'gsf':
                make_temporal_shift(self.feature_extractor, num_frames_clip, mode = temporal_shift_mode)
            elif temporal_shift_mode == 'hgsm' or temporal_shift_mode == 'hgsf' or temporal_shift_mode == 'hagsm':
                module_config = {'dilations': configs['dilations'], 'num_heads': configs['num_heads']}
                make_temporal_shift(self.feature_extractor, num_frames_clip, mode = temporal_shift_mode, configs=module_config)
        if cbam:
            # Replace SE with CBAM
            replace_se_with_cbam(self.feature_extractor)


        self.hidden_dim = self.feature_dim
        self.gru = GRUPrediction(self.feature_dim, num_classes, self.hidden_dim, num_layers=gru_layers)
        # self.transformer = TransformerPrediction(self.feature_dim, num_classes, self.hidden_dim, num_layers=3)
        # self.positional_encoding = PositionalEncoding(self.feature_dim, num_clips)

    def forward(self, x):
        batch_size, true_clip_len, channels, height, width = x.shape
        features = self.feature_extractor(x.view(-1, channels, height, width)).reshape(batch_size, true_clip_len, self.feature_dim)
        x = self.gru(features)
        return x
    
    def predict(self, seq):
        if not isinstance(seq, torch.Tensor):
            seq = torch.FloatTensor(seq)
        if len(seq.shape) == 4: # (L, C, H, W)
            seq = seq.unsqueeze(0) # (1, L, C, H, W)

        device = next(self.parameters()).device
        if seq.device != device:
            seq = seq.to(device)

        self.eval()
        with torch.no_grad():
            with torch.autocast(device_type='cuda'):
                pred = self.forward(seq) # (1, L, num_classes)
            pred = torch.softmax(pred, axis=2)
            pred_cls = torch.argmax(pred, axis=2)
            return pred_cls.cpu().numpy(), pred.cpu().numpy()




if __name__ == '__main__':
    device = torch.device("cpu")
    batch_data = torch.randn([8, 100, 3, 224, 224]).to(device)
    import json 
    with open('configs/model_configs/e2e_200_deephagsm.json', 'r') as f:
        configs = json.load(f)
    model = E2EModel(configs).to(device)
    output = model(batch_data)
    print(output.shape)  # Should be (8, 100, num_classes)
