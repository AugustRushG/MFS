import torch
import torch.nn as nn
import math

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

    def __init__(self, feat_dim, num_classes, num_heads=8, num_layers=1):
        super().__init__()
        self._transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=feat_dim, nhead=num_heads,
                dim_feedforward=feat_dim * 4,
                batch_first=True),
            num_layers=num_layers)
        self._fc_out = FCPrediction(feat_dim, num_classes)
        self._dropout = nn.Dropout()

    def forward(self, x):
        y = self._transformer(x)
        return self._fc_out(self._dropout(y))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=250):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x):
        # x: [B, T, D]
        return x + self.pe[:, :x.size(1)]
    

class Adapter(nn.Module):
    def __init__(self, feat_dim, bottleneck_dim=None):
        super().__init__()
        if bottleneck_dim is None:
            bottleneck_dim = feat_dim // 2
        self.norm = nn.LayerNorm(feat_dim)
        self.fc1  = nn.Linear(feat_dim, bottleneck_dim)
        self.act  = nn.GELU()
        # map back to feat_dim so head dimensions stay consistent
        self.fc2  = nn.Linear(bottleneck_dim, feat_dim)

    def forward(self, x):
        """
        x: Tensor of shape [B, T, feat_dim]
        returns: [B, T, feat_dim]
        """
        B, T, D = x.shape
        # flatten time and batch
        x_flat = x.view(B*T, D)
        # apply adapter MLP
        out = self.norm(x_flat)
        out = self.act(self.fc1(out))
        out = self.fc2(out)
        # restore shape
        out = out.view(B, T, D)
        # residual
        return x + out
    