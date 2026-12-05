import math, random, time
import torch
from train_torch import GPT, GPTConfig
from bpe import BPE

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def load_ids(path):
    with open(path) as f:
        return [int(x) for x in f.read().split()]

# Use the same data as training.
datasets = []
for path, w in [
    ('../data/code_github_bpe.txt', 0.4),
    ('../data/code_all_bpe.txt', 0.2),
    ('../data/distill_bpe.txt', 0.2),
    ('../data/knowledge_bpe.txt', 0.1),
    ('../data/tinystories_bpe.txt', 0.3),
]:
    ids = load_ids(path)
    if len(ids) > 100:
        datasets.append((ids, w))
total_w = sum(w for _, w in datasets)

def sample_batch(seq_len, batch_size):
    xs, ys = [], []
    for _ in range(batch_size):
        r = random.random() * total_w
        acc = 0.0
        chosen = datasets[0][0]
        for ids, w in datasets:
            acc += w
            if r <= acc:
                chosen = ids
                break
        start = random.randint(0, len(chosen) - seq_len - 2)
        chunk = chosen[start:start + seq_len + 1]
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    return xs, ys

cfg = GPTConfig(vocab=4000, seq_len=256, d_model=512, n_layers=8, n_heads=8)
print(f"params: {sum(p.numel() for p in GPT(cfg).parameters())/1e6:.2f}M")

for lr in [1e-4, 2e-4, 3e-4, 5e-4]:
    random.seed(42); torch.manual_seed(42)
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    best_val = float('inf')
    t0 = time.time()
    for step in range(500):
        model.train()
        xs, ys = sample_batch(256, 4)
        x = torch.tensor(xs, dtype=torch.long, device=device)
        y = torch.tensor(ys, dtype=torch.long, device=device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == 499:
            model.eval()
            with torch.no_grad():
                xv, yv = sample_batch(256, 4)
                xv = torch.tensor(xv, dtype=torch.long, device=device)
                yv = torch.tensor(yv, dtype=torch.long, device=device)
                _, lv = model(xv, yv)
            v = lv.item()
            best_val = min(best_val, v)
            print(f"lr={lr:.0e} step {step:4d}  train {loss.item():.4f}  val {v:.4f}  ({time.time()-t0:.0f}s)")
    print(f"lr={lr:.0e}  best_val={best_val:.4f}  total {time.time()-t0:.0f}s\n")
