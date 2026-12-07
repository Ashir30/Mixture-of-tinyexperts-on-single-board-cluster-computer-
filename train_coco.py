import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import json
import sys
import argparse
from transformers import AutoTokenizer

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model.vlm import TinyVLM

# ================= CONFIGURATION =================
parser = argparse.ArgumentParser(description="Train MoTE-VLM on a small COCO subset")
parser.add_argument("--data-dir", required=True, help="folder with COCO .jpg images (the first 200 are used)")
parser.add_argument("--epochs", type=int, default=350)
parser.add_argument("--batch-size", type=int, default=4)
args = parser.parse_args()

VOCAB_SIZE = 151643  # Qwen2.5-VL tokenizer vocabulary size (must match model/vlm.py)
PAD_TOKEN_ID = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = args.batch_size
NUM_EPOCHS = args.epochs
MAX_TEXT_LEN = 32

print("=" * 60)
print("🚀 MoTE-VLM Training with COCO Dataset")
print("=" * 60)
print(f"📱 Device: {DEVICE}")
if DEVICE == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print("=" * 60)

# ================= LOAD QWEN TOKENIZER =================
print("\n📚 Loading Qwen2.5-VL Tokenizer...")

try:
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"✅ Tokenizer loaded")
    print(f"   Vocab size: {tokenizer.vocab_size}")
    print(f"   Model vocab size: {VOCAB_SIZE}")
except Exception as e:
    print(f"❌ Error loading tokenizer: {e}")
    sys.exit(1)

# ================= DATASET =================
class COCODataset(Dataset):
    def __init__(self, image_folder):
        self.image_folder = image_folder
        self.image_files = sorted([f for f in os.listdir(image_folder) if f.endswith('.jpg')])[:200]
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Simple text prompts
        self.text_prompts = [
            "a photo",
            "an image", 
            "a picture",
            "a scene",
            "a view",
            "a photograph",
            "a snapshot",
            "a shot",
            "a capture",
            "a frame",
        ]
        
        print(f"✅ Loaded {len(self.image_files)} images")
        print(f"   Text prompts: {len(self.text_prompts)}")
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image
        img_path = os.path.join(self.image_folder, self.image_files[idx])
        try:
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
        except Exception as e:
            print(f"⚠️ Error loading {img_path}: {e}")
            image = torch.randn(3, 224, 224)
        
        # Get text
        text = self.text_prompts[idx % len(self.text_prompts)]
        
        # Tokenize
        tokens = tokenizer(
            text,
            padding='max_length',
            max_length=MAX_TEXT_LEN,
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = tokens['input_ids'].squeeze(0)
        
        # Keep token IDs inside the model's vocabulary range
        input_ids = torch.clamp(input_ids, max=VOCAB_SIZE - 1)
        
        return image, input_ids

def collate_fn(batch):
    images = torch.stack([item[0] for item in batch])
    input_ids = torch.stack([item[1] for item in batch])
    return images, input_ids

# ================= MAIN TRAINING =================
print("\n📦 Loading model...")

try:
    model = TinyVLM(vocab_size=VOCAB_SIZE).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=PAD_TOKEN_ID)
    print(f"✅ Model loaded with vocab size: {VOCAB_SIZE}")
    print(f"   Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    sys.exit(1)

# Load dataset
dataset = COCODataset(args.data_dir)
dataloader = DataLoader(
    dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=0
)

batches_per_epoch = len(dataloader)
total_steps_target = batches_per_epoch * NUM_EPOCHS

print(f"\n📊 Training Statistics:")
print(f"   Images: {len(dataset)}")
print(f"   Batch size: {BATCH_SIZE}")
print(f"   Batches per epoch: {batches_per_epoch}")
print(f"   Epochs: {NUM_EPOCHS}")
print(f"   Total steps: {total_steps_target}")
print(f"   Device: {DEVICE}")

# ================= TRAINING LOOP =================
losses = []
total_steps = 0

print("\n🚀 Starting training...\n")

try:
    for epoch in range(NUM_EPOCHS):
        epoch_losses = []
        
        for batch_idx, (images, input_ids) in enumerate(dataloader):
            # Move to device
            images = images.to(DEVICE)
            input_ids = input_ids.to(DEVICE)
            
            # Forward pass
            logits = model(images, input_ids)
            
            # Calculate loss (ignore padding)
            min_len = min(logits.size(1), input_ids.size(1))
            
            lm_loss = loss_fn(
                logits[:, :min_len].reshape(-1, VOCAB_SIZE),
                input_ids[:, :min_len].reshape(-1)
            )
            
            # Load balancing loss
            balance_loss = model.get_balance_loss()
            loss = lm_loss + 0.1 * balance_loss
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Record loss
            loss_value = loss.item()
            losses.append(loss_value)
            epoch_losses.append(loss_value)
            total_steps += 1
            
            # Print progress
            if total_steps % 500 == 0:
                avg_loss = sum(losses[-100:]) / min(100, len(losses))
                print(f"Step {total_steps:5d}/{total_steps_target} | Loss: {avg_loss:.4f} | Bal: {balance_loss.item():.4f}")
        
        # Epoch summary
        avg_epoch_loss = sum(epoch_losses) / len(epoch_losses)
        print(f"📊 Epoch {epoch+1:3d}/{NUM_EPOCHS} | Avg Loss: {avg_epoch_loss:.4f}")

except KeyboardInterrupt:
    print("\n⚠️ Training interrupted by user")
except Exception as e:
    print(f"\n❌ Training error: {e}")
    import traceback
    traceback.print_exc()

# ================= SAVE RESULTS =================
print("\n" + "=" * 60)
print("✅ Training Complete!")
print("=" * 60)
print(f"   Steps completed: {total_steps}")
if losses:
    print(f"   Final loss: {losses[-1]:.4f}")

# Save loss data
os.makedirs("logs", exist_ok=True)
with open("logs/loss.json", "w") as f:
    json.dump(losses, f)
print(f"✅ Loss data saved to logs/loss.json")

# Save the trained model
torch.save(model.state_dict(), "mote_vlm_trained.pth")
print(f"✅ Model saved to mote_vlm_trained.pth")
# ================= ROUTING STATISTICS =================
if total_steps > 0:
    print("\n" + "=" * 60)
    print("📊 Routing Distribution (Final Model)")
    print("=" * 60)
    
    for i, block in enumerate(model.blocks):
        counts = torch.bincount(block.last_routing.view(-1), minlength=4)
        total = counts.sum().item()
        print(f"\nBlock {i}:")
        for e, c in enumerate(counts):
            pct = 100 * c.item() / max(total, 1)
            bar = "█" * int(pct / 5)
            print(f"  Expert {e}: {c.item():3d} tokens ({pct:5.2f}%) {bar}")

print("\n" + "=" * 60)
print("Done.")
print("=" * 60)