# Math Fine-Tuning Hello World (RTX 5090 Edition)

This repository shows a compact, reproducible workflow to fine-tune a Llama-3 8B-style model on a step-by-step math dataset (GSM8K) using QLoRA + Unsloth memory optimizations. The goal is to teach the model chain-of-thought style reasoning.

---

## Goal

1. Run a short before evaluation with the base model.
2. Fine-tune on GSM8K-style stepwise solutions (instruction-following / Alpaca format).
3. Run an after evaluation and compare outputs and metrics.

---

## Prerequisites (what I am using for this specific code)

- OS: Linux (Ubuntu/Debian recommended)
- NVIDIA GPU with CUDA 12.x+
- Python 3.10+
- Conda (recommended) or another environment manager

---


## Installation

1. Create and activate a Conda environment

```bash
conda create --name unsloth_env python=3.10 -y
conda activate unsloth_env
```

2. Install Unsloth (from Git) and required core packages. Use precise versions for xformers/trl.

```bash
# Unsloth (install directly from the repo tag if desired)
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# Core runtime deps (install without deps to avoid conflicts)
pip install --no-deps "xformers<0.0.27" "trl<0.9.0" peft accelerate bitsandbytes

# Install the rest of the project requirements
pip install -r requirements.txt
```
Adjust versions to match your CUDA / PyTorch setup.

---

## Quick Usage


```bash
python src/train.py
```

---

## Status

Running and working well. My first fine-tuned-model
With 60 steps the model did not learn almost anything since it's so smart allready, but now my hands are free to fine tune anything. 

