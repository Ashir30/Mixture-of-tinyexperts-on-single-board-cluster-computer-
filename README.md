# MoTE-VLM: Mixture of Tiny Experts on a Raspberry Pi cluster

Code for the paper

> **Mixture of Tiny Experts for Resource-Constrained Vision-Language Models on Single Board Computer Clusters**
> Muhammad Ashir, Hirokazu Madokoro, Stephanie Nix (Iwate Prefectural University)
> *Proceedings of the 2026 12th International Conference on Computing and Artificial Intelligence (ICCAI 2026)*, ACM, pp. 448–452.
> DOI: [10.1145/3821244.3821315](https://doi.org/10.1145/3821244.3821315) · [Paper page and PDF](https://ashir30.github.io/Personal_Academic_Profile/papers/iccai2026-mote-vlm.html) · Best Presentation Award

MoTE-VLM splits the feed-forward computation of a vision-language model into small expert modules that run on separate Raspberry Pi 5 boards. A master node runs Qwen2.5-VL-3B, routes each multimodal token to one expert (top-1), sends the tokens to the expert nodes in parallel over TCP, and reassembles the results before generation.

## Repository layout

```
model/
  vision.py               MobileNetV3-Small image encoder
  fusion.py               joins the image embedding with the text tokens
  tinyformer.py           TinyFormer block: router, tiny experts, load-balancing loss
  vlm.py                  TinyVLM: encoder + TinyFormer blocks + LM head
  controller_parallel.py  master-node controller: routes tokens and calls the Pi experts in parallel
  qwen_mote_pipeline.py   end-to-end run: Qwen2.5-VL-3B embeddings -> Pi experts -> generation
pi_expert_server.py       expert server that runs on each Raspberry Pi (port 5000)
train_coco.py             training-stability experiment (200 COCO images, 350 epochs)
plot_loss.py              plots the training loss (figures/training_loss.png)
figures/                  training-loss figure
results/                  screenshots of the measured distributed runs (48.09 ms and 47.41 ms)
```

## Setup

```bash
pip install -r requirements.txt
```

Qwen2.5-VL-3B-Instruct is downloaded from Hugging Face on first use.

## Training-stability experiment

```bash
python train_coco.py --data-dir /path/to/coco_images
python plot_loss.py
```

The loss is written to `logs/loss.json` and the weights to `mote_vlm_trained.pth`.

## Distributed inference on the Pi cluster

1. On each Raspberry Pi (Python with PyTorch installed), start the expert server:

   ```bash
   python pi_expert_server.py
   ```

   Each node holds one tiny expert (2048 → 512 → 2048, about 2.1M parameters) and listens on port 5000. Tokens are sent with pickle, so use a trusted private network only.
2. Set the Pi IP addresses in `EXPERT_NODES` in `model/controller_parallel.py`.
3. On the master node:

```bash
cd model
python qwen_mote_pipeline.py --image /path/to/image.png
```

The controller prints the routing distribution and the connect, send and receive time for each expert.

## Citation

```bibtex
@inproceedings{ashir2026mote,
  author    = {Ashir, Muhammad and Madokoro, Hirokazu and Nix, Stephanie},
  title     = {Mixture of Tiny Experts for Resource-Constrained Vision-Language Models on Single Board Computer Clusters},
  booktitle = {Proceedings of the 2026 12th International Conference on Computing and Artificial Intelligence},
  series    = {ICCAI 2026},
  publisher = {ACM},
  pages     = {448--452},
  year      = {2026},
  doi       = {10.1145/3821244.3821315}
}
```
