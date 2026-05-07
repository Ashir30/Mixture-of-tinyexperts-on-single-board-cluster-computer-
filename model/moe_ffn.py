import torch
import torch.nn as nn
import torch.nn.functional as F

class TinyFFN(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))
class MoETwitterFFN(nn.Module):
    def __init__(self, dim, hidden_dim, num_experts=4):
        super().__init__()
        self.num_experts = num_experts

        self.router = nn.Linear(dim, num_experts)
        self.experts = nn.ModuleList([
            TinyFFN(dim, hidden_dim) for _ in range(num_experts)
        ])

    def forward(self, x):
        # x: [B, T, D]
        router_logits = self.router(x)
        weights = F.softmax(router_logits, dim=-1)  # [B, T, E]

        expert_outputs = []
        for i, expert in enumerate(self.experts):
            expert_out = expert(x)                   # [B, T, D]
            expert_outputs.append(expert_out.unsqueeze(-1))

        expert_outputs = torch.cat(expert_outputs, dim=-1)  # [B, T, D, E]
        output = torch.sum(expert_outputs * weights.unsqueeze(2), dim=-1)

        return output
                                                                                                   