import torch
import torch.nn as nn
from model.vision import VisionEncoder
from model.tinyformer import TinyFormerBlock
from model.fusion import SimpleFusion

class TinyVLM(nn.Module):
    def __init__(
        self,
        vocab_size=151643,
        layers=6,
        dim=256,
    ):
        super().__init__()

        self.embed = nn.Embedding(vocab_size, dim)
        self.vision = VisionEncoder(dim)
        self.fusion = SimpleFusion(dim)

        # IMPORTANT: TinyFormerBlock is already MoE-enabled internally
        self.blocks = nn.ModuleList(
            [TinyFormerBlock(dim) for _ in range(layers)]
        )

        self.lm_head = nn.Linear(dim, vocab_size)

    def forward(self, images, input_ids):
        # input_ids: [B, T]
        text_tokens = self.embed(input_ids)

        vision_tokens = self.vision(images)
        x = self.fusion(text_tokens, vision_tokens)

        for block in self.blocks:
            x = block(x)

        logits = self.lm_head(x)
        return logits

    def get_balance_loss(self):
        loss = 0.0
        for block in self.blocks:
            loss += block.balance_loss
        return loss

