import json
import numpy as np
import matplotlib.pyplot as plt

with open("logs/loss.json") as f:
    losses = json.load(f)

steps_per_epoch = 50  # 200 images / batch size 4
losses_array = np.array(losses)

# Convert steps to epochs — show ALL epochs
epochs = np.arange(1, len(losses_array) + 1) / steps_per_epoch

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.semilogy(epochs, losses_array, color="#2979A8", linewidth=0.6, alpha=0.85)

# Mean line for stable region (after initial drop)
stable = losses_array[200:]
mean_val = np.mean(stable)
ax.axhline(mean_val, color="#B03060", linewidth=1.0,
           linestyle="--", label=f"Mean (stable): {mean_val:.4f}")

ax.set_xlabel("Epochs", fontsize=10)
ax.set_ylabel("Loss (log scale)", fontsize=10)
ax.set_title("MoTE-VLM Training Loss", fontsize=10, fontweight="normal")
ax.legend(fontsize=8)
ax.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("training_loss.png", dpi=300, bbox_inches="tight")
print("✅ Done! training_loss.png saved with full epoch range.")