#!/usr/bin/env python3
"""
Optimized Controller for Raspberry Pi Cluster
Run this on your master PC
"""

import socket
import pickle
import torch
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

# ================= CONFIGURATION =================
EXPERT_NODES = {
    0: ("10.42.0.82", 5000),   # Expert 0
    1: ("10.42.0.145", 5000),  # Expert 1  
    2: ("10.42.0.152", 5000),  # Expert 2
}

NUM_EXPERTS = len(EXPERT_NODES)
SOCKET_TIMEOUT = 30
MAX_RETRY = 2
MAX_WORKERS = NUM_EXPERTS
BATCH_SIZE = 32

print("=" * 60)
print("🚀 MoTE-VLM Optimized Controller")
print(f"📡 Experts: {NUM_EXPERTS} nodes")
print(f"⚡ Batch Size: {BATCH_SIZE}")
print(f"🔧 Workers: {MAX_WORKERS}")
print("=" * 60)


# ================= SIMPLE GATING =================
def simple_gate(token):
    """Assign token to expert based on hash (deterministic)"""
    return int(torch.sum(token).item()) % NUM_EXPERTS


# ================= NETWORK SEND =================
def send_batch_to_expert(expert_id, batch_tokens):
    """Send batch of tokens to expert node"""
    
    ip, port = EXPERT_NODES[expert_id]
    start_total = time.time()
    
    for attempt in range(MAX_RETRY):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
                client.settimeout(SOCKET_TIMEOUT)
                
                # Connect
                connect_start = time.time()
                client.connect((ip, port))
                connect_time = time.time() - connect_start
                
                # Send
                send_start = time.time()
                client.sendall(pickle.dumps(batch_tokens))
                send_time = time.time() - send_start
                
                # Receive with length prefix (FIXED)
                recv_start = time.time()
                
                # First, read the message size (4 bytes)
                size_data = b""
                while len(size_data) < 4:
                    packet = client.recv(4 - len(size_data))
                    if not packet:
                        raise RuntimeError("No size data received")
                    size_data += packet
                
                msg_size = int.from_bytes(size_data, 'big')
                
                # Then read the actual data
                data = b""
                while len(data) < msg_size:
                    packet = client.recv(min(8192, msg_size - len(data)))
                    if not packet:
                        break
                    data += packet
                
                recv_time = time.time() - recv_start
                total_time = time.time() - start_total
                
                if len(data) == 0:
                    print(f"⚠ Expert {expert_id} returned empty data")
                    continue
                
                output = pickle.loads(data)
                
                # Print stats for large batches only
                if batch_tokens.shape[0] > 10:
                    print(f"\n📡 Expert {expert_id} ({ip})")
                    print(f"   Tokens   : {batch_tokens.shape[0]}")
                    print(f"   Connect  : {connect_time*1000:.2f} ms")
                    print(f"   Send     : {send_time*1000:.2f} ms")
                    print(f"   Receive  : {recv_time*1000:.2f} ms")
                    print(f"   TOTAL    : {total_time*1000:.2f} ms")
                    print(f"   ms/token : {total_time*1000/batch_tokens.shape[0]:.2f} ms")
                
                return expert_id, output
                
        except Exception as e:
            print(f"❌ Expert {expert_id} attempt {attempt+1} failed: {e}")
            time.sleep(0.1)
    
    return expert_id, None


# ================= MOTE FORWARD =================
def mote_forward(tokens):
    """Main MoTE forward pass"""
    
    original_device = tokens.device
    original_dtype = tokens.dtype
    num_tokens = tokens.shape[0]
    
    controller_start = time.time()
    
    print(f"\n🔄 Processing {num_tokens} tokens...")
    
    # ROUTING
    routing = defaultdict(list)
    routing_index = defaultdict(list)
    
    for i, token in enumerate(tokens):
        expert_id = simple_gate(token)
        routing[expert_id].append(token.unsqueeze(0))
        routing_index[expert_id].append(i)
    
    # Print routing distribution
    print("\n📊 Routing Distribution:")
    total_assigned = 0
    for expert_id, token_list in routing.items():
        count = len(token_list)
        total_assigned += count
        percentage = (count / num_tokens) * 100
        print(f"   Expert {expert_id}: {count} tokens ({percentage:.1f}%)")
    
    # PREPARE BATCHES
    expert_batches = {}
    for expert_id, token_list in routing.items():
        if token_list:
            batch = torch.cat(token_list, dim=0)
            expert_batches[expert_id] = batch.float().cpu()
    
    # Initialize outputs
    outputs = [None] * num_tokens
    
    # PARALLEL EXECUTION
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(send_batch_to_expert, expert_id, batch): expert_id
            for expert_id, batch in expert_batches.items()
        }
        
        for future in as_completed(futures):
            expert_id, expert_output = future.result()
            indices = routing_index[expert_id]
            original_tokens = routing[expert_id]
            
            # FALLBACK
            if expert_output is None:
                print(f"⚠ Fallback for Expert {expert_id} (using identity)")
                for idx, tok in zip(indices, original_tokens):
                    outputs[idx] = tok
                continue
            
            expert_output = expert_output.to(original_dtype)
            
            # RESTORE ORDER
            for idx, out in zip(indices, expert_output):
                outputs[idx] = out.unsqueeze(0)
    
    # FINAL SAFETY CHECK
    for i in range(num_tokens):
        if outputs[i] is None:
            outputs[i] = tokens[i].unsqueeze(0)
    
    result = torch.cat(outputs, dim=0).to(original_device)
    controller_time = time.time() - controller_start
    
    print(f"\n✅ Controller finished in {controller_time*1000:.2f} ms")
    print(f"   Output shape: {result.shape}")
    
    return result


# ================= TEST =================
if __name__ == "__main__":
    print("\n🔧 Testing controller with random tokens...")
    
    test_sizes = [50, 100, 200]
    
    for size in test_sizes:
        print(f"\n{'='*50}")
        print(f"TESTING WITH {size} TOKENS")
        print('='*50)
        
        tokens = torch.randn(size, 2048)
        
        start = time.time()
        output = mote_forward(tokens)
        end = time.time()
        
        print(f"\n✅ Test complete: {size} tokens")
        print(f"   Total time: {(end-start)*1000:.2f} ms")
        print(f"   ms/token: {(end-start)*1000/size:.2f} ms")
        
        time.sleep(2)