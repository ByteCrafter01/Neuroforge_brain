"""
NeuroForge — EEG Neural Network Encoders
==========================================
Contains all neural network architectures for EEG encoding:

1. EEGNet         - Simple 3-class classifier (fire/water/apple)
2. EEGNetZeroShot - Projects EEGNet logits to CLIP space
3. NICEEEGEncoder - Research-grade Conv+Transformer encoder
4. SixChannelAdapter - Adapts 6ch input for NICEEEGEncoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import Config


class EEGNet(nn.Module):
    """
    Lightweight EEG classifier.
    Input:  (B, 63*65) flattened EEG features
    Output: (B, 3) logits for fire/water/apple
    """

    def __init__(self, input_size=None, num_classes=None):
        super().__init__()
        input_size = input_size or Config.MODEL_INPUT_SIZE
        num_classes = num_classes or Config.NUM_CLASSES

        self.net = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.6),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.6),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class EEGNetZeroShot(nn.Module):
    """
    Zero-shot EEG encoder.
    Wraps EEGNet and projects its logits into CLIP embedding space.

    Input:  (B, 63*65) flattened EEG
    Output: (embedding, logits) where embedding is (B, 768) L2-normalized
    """

    def __init__(self, base_model, clip_dim=None):
        super().__init__()
        self.base = base_model
        clip_dim = clip_dim or Config.CLIP_DIM

        self.proj = nn.Sequential(
            nn.Linear(Config.NUM_CLASSES, 128),
            nn.ReLU(),
            nn.Linear(128, clip_dim),
        )

    def forward(self, x):
        logits = self.base(x)
        embedding = F.normalize(self.proj(logits), dim=-1)
        return embedding, logits


class EEGConvBlock(nn.Module):
    """Conv1D + BatchNorm + GELU + Dropout block."""

    def __init__(self, in_ch, out_ch, kernel=3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=kernel // 2),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(0.3),
        )

    def forward(self, x):
        return self.block(x)


class NICEEEGEncoder(nn.Module):
    """
    Research-grade EEG-to-CLIP encoder.

    Architecture:
        Conv1D stack (channels: 64→128→256→512→512)
        → Adaptive pool to 64 timesteps
        → CLS token + positional encoding
        → 6-layer Transformer encoder (8 heads)
        → Project CLS token to 768-dim CLIP space

    Input:  (B, 64, 250) raw EEG
    Output: (B, 768) L2-normalized CLIP embedding
    """

    def __init__(self, eeg_channels=None, eeg_samples=None, embed_dim=None):
        super().__init__()
        eeg_channels = eeg_channels or Config.NICE_CHANNELS
        eeg_samples = eeg_samples or Config.NICE_SAMPLES
        embed_dim = embed_dim or Config.NICE_EMBED_DIM

        self.conv = nn.Sequential(
            EEGConvBlock(eeg_channels, 128, 7),
            EEGConvBlock(128, 256, 5),
            EEGConvBlock(256, 512, 3),
            EEGConvBlock(512, 512, 3),
            nn.AdaptiveAvgPool1d(64),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=512, nhead=8, dim_feedforward=2048,
            dropout=0.1, activation='gelu',
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=6)

        self.proj = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, embed_dim),
        )

        self.cls = nn.Parameter(torch.randn(1, 1, 512) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, 65, 512) * 0.02)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        B = x.shape[0]
        x = self.conv(x).permute(0, 2, 1)  # (B, 64, 512)
        x = torch.cat([self.cls.expand(B, -1, -1), x], dim=1)  # (B, 65, 512)
        x = x + self.pos
        x = self.transformer(x)
        return F.normalize(self.proj(x[:, 0]), dim=-1)


def load_eegnet_zeroshot(model_path=None, device=None):
    """
    Load the pre-trained EEGNet + ZeroShot projection.

    Returns:
        EEGNetZeroShot model in eval mode.
    """
    model_path = model_path or Config.MODEL_PATH
    device = device or Config.DEVICE

    base = EEGNet().to(device)
    state = torch.load(model_path, map_location=device, weights_only=True)
    base.load_state_dict(state)
    base.eval()

    model = EEGNetZeroShot(base).to(device)
    model.eval()
    return model
