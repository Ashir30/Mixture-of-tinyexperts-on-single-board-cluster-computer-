import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyFormerBlock(nn.Module):
    def __init__(self, dim, num_experts=4, hidden_dim=512):
        super().__init__()

        self.norm = nn.LayerNorm(dim)

        # Router
        self.router = nn.Linear(dim, num_experts)

        # Experts (FFNs)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, dim)
            )
            for _ in range(num_experts)
        ])

        self.num_experts = num_experts

        # For statistics & loss
        self.last_routing = None
        self.balance_loss = torch.tensor(0.0)

    def forward(self, x):
        B, T, D = x.shape

        h = self.norm(x)

        # -------- ROUTING --------
        router_logits = self.router(h)              # [B, T, E]
        router_probs = F.softmax(router_logits, -1)
        expert_ids = router_probs.argmax(dim=-1)    # [B, T]

        self.last_routing = expert_ids.detach()

        # -------- LOAD BALANCE LOSS --------
        expert_usage = torch.bincount(
            expert_ids.view(-1),
            minlength=self.num_experts
        ).float()

        expert_usage = expert_usage / expert_usage.sum()
        uniform = torch.full_like(expert_usage, 1.0 / self.num_experts)

        self.balance_loss = F.mse_loss(expert_usage, uniform)

        # -------- EXPERT EXECUTION --------
        out = torch.zeros_like(h)

        for i, expert in enumerate(self.experts):
            mask = expert_ids == i
            if mask.any():
                out[mask] = expert(h[mask])

        return x + out
