import socket
import pickle
import struct
import torch
import torch.nn as nn
import random

PORT = 5000

# ✅ Your Raspberry Pi Expert Nodes
EXPERT_NODES = {
    0: "10.42.0.82",
    1: "10.42.0.145",
    2: "10.42.0.152"
}


# -----------------------------
# Tiny Router (Gating Network)
# -----------------------------
class TinyRouter(nn.Module):
    def __init__(self, d_model=512, num_experts=3):
        super().__init__()
        self.linear = nn.Linear(d_model, num_experts)

    def forward(self, x):
        logits = self.linear(x)
        return torch.argmax(logits, dim=-1)


router = TinyRouter()
router.eval()


# -----------------------------
# Safe Socket Receive
# -----------------------------
def recv_full(sock, size):
    data = b""
    while len(data) < size:
        packet = sock.recv(size - len(data))
        if not packet:
            return None
        data += packet
    return data


# -----------------------------
# Send Token To Expert Node
# -----------------------------
def send_to_expert(ip, tokens):

    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    try:
        client.connect((ip, PORT))

        data = pickle.dumps(tokens)

        # Send message length first
        client.sendall(struct.pack(">I", len(data)))
        client.sendall(data)

        # Receive response size
        size_data = recv_full(client, 4)
        if not size_data:
            raise RuntimeError("No response size received")

        msg_size = struct.unpack(">I", size_data)[0]

        # Receive response payload
        response = recv_full(client, msg_size)
        output = pickle.loads(response)

        client.close()
        return output

    except Exception as e:
        print(f"Connection failed to {ip}: {e}")
        return None


# -----------------------------
# MoTE Forward Pass
# -----------------------------
def mote_forward(tokens):

    outputs = []
    routing_stats = {0:0, 1:0, 2:0}

    for token in tokens:

        token = token.unsqueeze(0)

        expert_id = router(token).item()
        routing_stats[expert_id] += 1

        print(f"Token routed to Expert {expert_id}")

        ip = EXPERT_NODES.get(expert_id)
        result = send_to_expert(ip, token)

        if result is None:
            outputs.append(token)
        else:
            outputs.append(result)

    print("\nRouting Distribution:")
    for k,v in routing_stats.items():
        print(f"Expert {k}: {v} tokens")

    return torch.cat(outputs, dim=0)


# -----------------------------
# TEST RUN
# -----------------------------
if __name__ == "__main__":

    print("Controller started...")

    # Fake token batch
    tokens = torch.randn(50, 512)

    output = mote_forward(tokens)

    print("Output Shape:", output.shape)
    print("Controller finished.")