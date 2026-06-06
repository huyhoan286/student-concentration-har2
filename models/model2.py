import timm
import torch
import torch.nn as nn

from config import M2, NUM_CLASSES


class Model2(nn.Module):
    """EfficientNet-B0 (per-frame) + Bi-LSTM (temporal) classifier."""

    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            M2["backbone"], pretrained=True, num_classes=0
        )
        feat_dim = self.backbone.num_features

        self.lstm = nn.LSTM(
            input_size  = feat_dim,
            hidden_size = M2["lstm_hidden"],
            num_layers  = M2["lstm_layers"],
            batch_first = True,
            bidirectional = True,
            dropout     = M2["dropout"] if M2["lstm_layers"] > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(M2["dropout"]),
            nn.Linear(M2["lstm_hidden"] * 2, NUM_CLASSES),
        )

    def forward(self, x):
        # x: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        x_flat = x.view(B * T, C, H, W)
        feats  = self.backbone(x_flat)          # [B*T, feat_dim]
        feats  = feats.view(B, T, -1)           # [B, T, feat_dim]
        out, _ = self.lstm(feats)               # [B, T, hidden*2]
        last   = out[:, -1, :]                  # last timestep
        return self.head(last)
