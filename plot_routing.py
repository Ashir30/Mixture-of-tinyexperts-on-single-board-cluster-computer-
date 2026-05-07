import json
import matplotlib.pyplot as plt

with open("logs/routing.json") as f:
    routing = json.load(f)

totals = {}

for step in routing:
    for block, counts in step.items():
        for i, c in enumerate(counts):
            key = f"{block}_expert_{i}"
            totals[key] = totals.get(key, 0) + c

names = list(totals.keys())
values = list(totals.values())

plt.figure()
plt.bar(range(len(names)), values)
plt.xticks(range(len(names)), names, rotation=90)
plt.title("Expert Utilization")
plt.tight_layout()
plt.savefig("logs/expert_utilization.png")
plt.show()
