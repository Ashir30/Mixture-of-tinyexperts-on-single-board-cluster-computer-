import torch
import torch.nn as nn

class SimpleFusion(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.ln = nn.LayerNorm(dim)

    def forward(self, text_tokens, vision_embed):
        # vision_embed: [B, D]
        vision_embed = vision_embed.unsqueeze(1)
        fused = torch.cat([vision_embed, text_tokens], dim=1)
        return self.ln(fused)
