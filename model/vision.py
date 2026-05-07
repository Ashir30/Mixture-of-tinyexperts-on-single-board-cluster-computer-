import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small

class VisionEncoder(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        backbone = mobilenet_v3_small(weights="DEFAULT")
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(576, out_dim)

    def forward(self, images):
        x = self.features(images)
        x = self.pool(x).flatten(1)
        x = self.proj(x)
        return x
