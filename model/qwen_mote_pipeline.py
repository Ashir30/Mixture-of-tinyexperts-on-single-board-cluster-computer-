import argparse
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
from controller_parallel import mote_forward


parser = argparse.ArgumentParser(description="Qwen2.5-VL-3B with MoTE experts on a Raspberry Pi cluster")
parser.add_argument("--image", required=True, help="path to the input image")
parser.add_argument("--max-new-tokens", type=int, default=1000)
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading Qwen2.5-VL...")


model = AutoModelForImageTextToText.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct",
    dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    device_map="auto"
)

processor = AutoProcessor.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct",
    use_fast=False
)

model.eval()

print("Model Loaded Successfully")


image = Image.open(args.image).convert("RGB")


messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "Describe this image in detail. Explain objects, environment, colors, and possible context."}
        ]
    }
]

text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = processor(
    text=text,
    images=image,
    return_tensors="pt"
)

inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

print("Input Prepared")


with torch.no_grad():

    outputs = model(
        **inputs,
        output_hidden_states=True,
        use_cache=False
    )

inputs_embeds = outputs.hidden_states[0]

attention_mask = inputs["attention_mask"]

print("Fusion Embeddings:", inputs_embeds.shape)


tokens = inputs_embeds.squeeze(0).detach().cpu()

processed_tokens = mote_forward(tokens)

processed_tokens = processed_tokens.unsqueeze(0)

# Restore device + dtype
processed_tokens = processed_tokens.to(
    DEVICE,
    dtype=inputs_embeds.dtype
)

print("MoTE Processed Tokens:", processed_tokens.shape)

# ------------------------------------------------
# STEP 3: MODIFIED EMBEDDINGS
# ------------------------------------------------
with torch.no_grad():

    generated_ids = model.generate(
        inputs_embeds=processed_tokens,
        attention_mask=attention_mask,
        max_new_tokens=args.max_new_tokens,
        do_sample=False
    )

# ------------------------------------------------
# DECODE OUTPUT
# ------------------------------------------------
result = processor.decode(
    generated_ids[0],
    skip_special_tokens=True
)

print("\n===== MODEL OUTPUT =====")
print(result)
