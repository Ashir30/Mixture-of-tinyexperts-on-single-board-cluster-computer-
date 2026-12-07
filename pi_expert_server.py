#!/usr/bin/env python3
"""
TinyExpert server for a Raspberry Pi expert node.
Run this on each Raspberry Pi. It receives a batch of tokens from the master
controller (model/controller_parallel.py), applies its tiny expert
(2048 -> 512 -> 2048, about 2.1M parameters, residual with scale 0.1) and sends
the result back with a 4-byte length prefix.

Note: data is exchanged with pickle, so run this only on a trusted private network.
"""

import socket
import pickle
import torch
import torch.nn as nn
import threading
import time
import uuid

# Configuration
HOST = "0.0.0.0"
PORT = 5000

# Model configuration
D_MODEL = 2048
HIDDEN = 512
SCALE = 0.1

print("=" * 50)
print(f"🚀 TinyExpert Server Starting...")
print(f"📡 Port: {PORT}")
print(f"🧠 Model: {D_MODEL} -> {HIDDEN} -> {D_MODEL}")
print("=" * 50)


# -------------------------
# Tiny Expert Model
# -------------------------
class TinyExpert(nn.Module):
    def __init__(self, d_model=D_MODEL, hidden=HIDDEN, scale=SCALE):
        super().__init__()
        self.scale = scale
        self.fc1 = nn.Linear(d_model, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, d_model)

        print(f"✅ TinyExpert initialized: {d_model}->{hidden}->{d_model}")

    def forward(self, x):
        return x + self.scale * self.fc2(self.act(self.fc1(x)))


# Load model
expert = TinyExpert()
expert.eval()
print("✅ Model loaded and ready")


# -------------------------
# Client Handler
# -------------------------
def handle_client(conn, addr):
    request_id = str(uuid.uuid4())[:8]
    print(f"\n📡 [{request_id}] Connected from {addr}")

    total_start = time.time()

    try:
        # Receive data
        recv_start = time.time()
        data = b""
        while True:
            packet = conn.recv(8192)
            if not packet:
                break
            data += packet
        recv_time = time.time() - recv_start

        if len(data) == 0:
            print(f"⚠ [{request_id}] Empty data received")
            return

        # Deserialize
        tokens = pickle.loads(data)
        tokens = tokens.cpu().float()

        print(f"📦 [{request_id}] Tokens: {tokens.shape}")

        # Process
        compute_start = time.time()
        with torch.no_grad():
            output = expert(tokens)
        compute_time = time.time() - compute_start

        # Send response with length prefix
        send_start = time.time()
        output_data = pickle.dumps(output.cpu())
        # Send length first (4 bytes)
        conn.sendall(len(output_data).to_bytes(4, 'big'))
        # Then send actual data
        conn.sendall(output_data)
        send_time = time.time() - send_start

        total_time = time.time() - total_start

        # Print stats
        print(f"\n🧠 [{request_id}] STATS:")
        print(f"   Tokens    : {tokens.shape[0]}")
        print(f"   Receive   : {recv_time*1000:.2f} ms")
        print(f"   Compute   : {compute_time*1000:.2f} ms")
        print(f"   Send      : {send_time*1000:.2f} ms")
        print(f"   TOTAL     : {total_time*1000:.2f} ms")
        print(f"   ms/token  : {compute_time*1000/tokens.shape[0]:.2f} ms")

    except BrokenPipeError:
        print(f"⚠ [{request_id}] Client disconnected early")
    except Exception as e:
        print(f"❌ [{request_id}] Error: {e}")
    finally:
        conn.close()
        print(f"🔒 [{request_id}] Connection closed")

# -------------------------
# Main Server Loop
# -------------------------
def start_server():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    try:
        server.bind((HOST, PORT))
        server.listen(5)
        print(f"\n✅ Server listening on {HOST}:{PORT}")
        print("Press Ctrl+C to stop\n")

        while True:
            conn, addr = server.accept()
            thread = threading.Thread(target=handle_client, args=(conn, addr))
            thread.daemon = True
            thread.start()

    except KeyboardInterrupt:
        print("\n🛑 Server shutting down...")
    except Exception as e:
        print(f"❌ Server error: {e}")
    finally:
        server.close()
        print("✅ Server stopped")


if __name__ == "__main__":
    start_server()
