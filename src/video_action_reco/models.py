import torch
import timm

import torch.nn as nn
import torchvision.models as models

from models.shift import make_temporal_shift 

def get_resnet(model_depth=50, pretrained=True):
    if model_depth == 18:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    elif model_depth == 34:
        model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
    elif model_depth == 50:
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    elif model_depth == 101:
        model = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
    elif model_depth == 152:
        model = models.resnet152(weights=models.ResNet152_Weights.DEFAULT)
    else:
        raise ValueError("Unsupported ResNet depth: {}".format(model_depth))
    return model

def get_inception_v3(pretrained=True, aux_logits=False):
    model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT, aux_logits=aux_logits)
    return model

# BNInception is not in torchvision, but available in pytorch-image-models (timm)
try:
    def get_bn_inception(pretrained=True):
        model = timm.create_model('bninception', pretrained=pretrained)
        return model
except ImportError:
    def get_bn_inception(pretrained=True):
        raise ImportError("timm is required for BNInception. Install with `pip install timm`.")

# Example usage:
# resnet50 = get_resnet(50, pretrained=True)
# inception_v3 = get_inception_v3(pretrained=True)
class VideoModel(nn.Module):
    def __init__(self, model_config):
        super().__init__()
        self.backbone = model_config.get('backbone', 'resnet')
        self.pretrained = model_config.get('pretrained', True)
        self.mode = model_config.get('mode', 'hagsm')
        self.num_classes = model_config.get('num_classes', 1000)

        if self.backbone.startswith('resnet'):
            model_depth = int(self.backbone.split('_')[-1])
            self.backbone = get_resnet(model_depth, self.pretrained)
            feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif self.backbone == 'inception_v3':
            self.backbone = get_inception_v3(self.pretrained, aux_logits=False)
            feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif self.backbone == 'bn_inception':
            self.backbone = get_bn_inception(self.pretrained)
            feature_dim = self.backbone.get_classifier().in_features
            self.backbone.reset_classifier(0)
        else:
            raise ValueError(f"Unknown backbone: {self.backbone}")

        if self.mode in ['hagsm', 'hgsf', 'hgsm']:
            module_config  = {'dilations': model_config['dilations'], 'num_heads': model_config['num_heads']}
        else:
            module_config = None
        make_temporal_shift(self.backbone, model_config['clip_len'], self.mode, configs=module_config)

        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(feature_dim, self.num_classes)

    def forward(self, x):
        # x in shape (B, T, C, H, W) for video input
        batch_size, clip_len, channels, height, width = x.shape
        x = x.view(-1, channels, height, width)  # Reshape to (B*T, C, H, W)
        features = self.backbone(x) # in shape (B*T, feature_dim)
        if isinstance(features, tuple):  # For inception_v3, output is (logits, aux)
            features = features[0]
        
        features = features.view(batch_size, clip_len, -1)  # Reshape back to (B, T, feature_dim)
        features = features.mean(dim=1) # Aggregate features over time dimension [B, feature_dim]
        x = self.dropout(features)
        x = self.fc(x) # in shape (B, num_classes)
        # x = torch.softmax(x, dim=1)  # Apply softmax for classification
        return x

# Example usage:
# model = BackboneClassifier('resnet', num_classes=10, model_depth=50, pretrained=True)
# model = BackboneClassifier('inception_v3', num_classes=10, pretrained=True)
# model = BackboneClassifier('bn_inception', num_classes=10, pretrained=True)

if __name__ == "__main__":
    model_config = {
        'backbone': 'resnet_50',
        'pretrained': True,
        'mode': 'hagsm',
        'clip_len': 100,
        'dilations': [1, 2, 4],
        'num_heads': 8,
        'num_classes': 10
    }
    # Example instantiation
    model = VideoModel(model_config)
    dummy_input = torch.randn(1, 100, 3, 224, 224)  # Batch size of 1, 3 channels, 224x224 image
    output = model(dummy_input)
    print(output)
