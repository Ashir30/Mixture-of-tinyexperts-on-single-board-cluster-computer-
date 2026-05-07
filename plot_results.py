import matplotlib.pyplot as plt

# -----------------------------
# Experiment 1 vs Experiment 3
# -----------------------------

labels = ["Single Node", "Distributed Cluster"]

latencies = [
    17.33,   # <-- Your single node latency
    91.67    # <-- Your distributed latency
]

plt.figure()
plt.bar(labels, latencies)

plt.xlabel("Execution Mode")
plt.ylabel("Latency (ms)")
plt.title("Latency Comparison: Single Node vs Distributed MoE")

plt.savefig("latency_comparison.png", dpi=300)
plt.show()

import matplotlib.pyplot as plt

# -----------------------------
# Network Delay Sensitivity
# -----------------------------

network_delay = [1, 3, 5, 10]   # ms

total_latency = [
    70,     # Replace with your result
    91.67,
    110,
    150
]

plt.figure()
plt.plot(network_delay, total_latency, marker='o')

plt.xlabel("Simulated Network Delay (ms)")
plt.ylabel("Total Inference Latency (ms)")
plt.title("Impact of Network Delay on Distributed MoE")

plt.savefig("network_sensitivity.png", dpi=300)
plt.show()
