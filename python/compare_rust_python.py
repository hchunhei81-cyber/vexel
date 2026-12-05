# python/compare_rust_python.py
import torch, json, subprocess
from train_torch import GPT, GPTConfig
from bpe import BPE

# PyTorch
cfg = GPTConfig(vocab=4000, seq_len=256, d_model=256, n_layers=6, n_heads=8)
model = GPT(cfg).to('mps')
model.load_state_dict(torch.load('../ckpt_bpe_step5000.pt', map_location='mps'))
model.eval()

tokens = [0, 1, 2, 3]
pt_input = torch.tensor([tokens], dtype=torch.long, device='mps')
with torch.no_grad():
    logits_pt, _ = model(pt_input)
logits_pt = logits_pt[0].cpu().numpy()

# Rust side (using cargo test or a standalone binary).
# Assume the Rust side writes logits to JSON.
# For now, validate only the PyTorch side.
print(f"PyTorch logits shape: {logits_pt.shape}")
print(f"PyTorch logits[0][:5]: {logits_pt[0][:5]}")