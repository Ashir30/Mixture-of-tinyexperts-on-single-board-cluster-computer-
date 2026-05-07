import matplotlib.pyplot as plt

# Routing Results
experts = ['Expert 0', 'Expert 1', 'Expert 2']
tokens = [12, 22, 16]

# ---- Graph 1: Token Distribution ----
plt.figure()
plt.bar(experts, tokens)
plt.xlabel("Experts")
plt.ylabel("Number of Tokens")
plt.title("Token Distribution Across SBC Experts")
plt.savefig("MoTE_routing_distribution.png")
plt.show()

# ---- Graph 2: Percentage Utilization ----
total = sum(tokens)
percent = [(t/total)*100 for t in tokens]

plt.figure()
plt.bar(experts, percent)
plt.xlabel("Experts")
plt.ylabel("Utilization (%)")
plt.title("MoTE_routing_Percentage")
plt.savefig("MoTE_routing_percentage.png")
plt.show()
