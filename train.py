import torch
import time
from model.vlm import TinyVLM

# -----------------------------
# Fake tokenizer
# -----------------------------
VOCAB_SIZE = 32000
PAD_TOKEN_ID = 0

def fake_tokenizer(texts, max_len=18):
    return torch.randint(1, VOCAB_SIZE, (len(texts), max_len))

# -----------------------------
# Simulation Settings
# -----------------------------
DEVICE = "cpu"

NETWORK_LATENCY = 0.003  # 3ms simulated SBC delay

EXPERT_NODE_MAP = {
    0: 0,  # local
    1: 1,  # remote
    2: 2,
    3: 3
}

# -----------------------------
# Setup
# -----------------------------
model = TinyVLM(vocab_size=VOCAB_SIZE).to(DEVICE)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
loss_fn = torch.nn.CrossEntropyLoss(ignore_index=PAD_TOKEN_ID)

# -----------------------------
# Monkey Patch Experts
# (Inject latency inside expert forward)
# -----------------------------
for block in model.blocks:
    for expert_id, expert in enumerate(block.experts):

        original_forward = expert.forward

        def patched_forward(x, eid=expert_id, orig=original_forward):
            if EXPERT_NODE_MAP[eid] != 0:
                time.sleep(NETWORK_LATENCY)
            return orig(x)

        expert.forward = patched_forward

# -----------------------------
# Dummy batch
# -----------------------------
texts = ["a cat on the table", "a man riding a bike"]
input_ids = fake_tokenizer(texts).to(DEVICE)
images = torch.randn(2, 3, 224, 224).to(DEVICE)

# -----------------------------
# Forward with Timing
# -----------------------------
start_time = time.time()

logits = model(images, input_ids)

total_latency = (time.time() - start_time) * 1000

print("Logits shape:", logits.shape)
print("Total Distributed Latency: %.2f ms" % total_latency)

# -----------------------------
# Loss
# -----------------------------
logits_len = logits.size(1)
target_len = input_ids.size(1)

min_len = min(logits_len, target_len)

lm_loss = loss_fn(
    logits[:, :min_len].reshape(-1, VOCAB_SIZE),
    input_ids[:, :min_len].reshape(-1)
)

balance_loss = model.get_balance_loss()
loss = lm_loss + 0.1 * balance_loss

optimizer.zero_grad()
loss.backward()
optimizer.step()

print("Loss:", loss.item())
print("STEP 8 (Cluster Simulation) COMPLETED SUCCESSFULLY")

# -----------------------------
# Routing Statistics
# -----------------------------
print("\n--- Routing Distribution ---")

for i, block in enumerate(model.blocks):
    counts = torch.bincount(
        block.last_routing.view(-1),
        minlength=4
    )
    total = counts.sum().item()

    print(f"Block {i}:")
    for e, c in enumerate(counts):
        pct = 100 * c.item() / max(total, 1)
        print(f"  Expert {e}: {c.item()} tokens ({pct:.2f}%)")
