import math, random, time, json
import torch
import torch.nn.functional as F
from train_torch import GPT, GPTConfig
from bpe import BPE

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def load_ids(path):
    with open(path) as f:
        return [int(x) for x in f.read().split()]

def get_lr(step, warmup, total, max_lr, min_lr):
    if step < warmup: return max_lr * (step + 1) / warmup
    if step >= total: return min_lr
    p = (step - warmup) / (total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * p))

class BpeDataset:
    def __init__(self, paths_weights):
        self.datasets = []
        for path, w in paths_weights:
            ids = load_ids(path)
            if len(ids) > 100:
                self.datasets.append((ids, w))
                print(f"  loaded {path}: {len(ids)} tokens, weight={w}")
        self.total_w = sum(w for _, w in self.datasets)

    def sample_batch(self, seq_len, batch_size):
        xs, ys = [], []
        for _ in range(batch_size):
            r = random.random() * self.total_w
            acc = 0.0
            chosen = self.datasets[0][0]
            for ids, w in self.datasets:
                acc += w
                if r <= acc:
                    chosen = ids
                    break
            start = random.randint(0, len(chosen) - seq_len - 2)
            chunk = chosen[start:start + seq_len + 1]
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        return xs, ys

def main():
    ds = BpeDataset([
        ('../data/code_instruction_sft_bpe.txt', 0.3),
        ('../data/code_github_bpe.txt', 0.3),
        ('../data/code_all_bpe.txt', 0.2),
        ('../data/distill_bpe.txt', 0.2),
        ('../data/knowledge_bpe.txt', 0.1),
        ('../data/tinystories_bpe.txt', 0.3),
    ])

    vocab_size = 4000
    cfg = GPTConfig(vocab=vocab_size, seq_len=256, d_model=512, n_layers=8, n_heads=8)
    model = GPT(cfg).to(device)
    model.load_state_dict(torch.load('../best_ckpt.pt', map_location=device))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params/1e6:.2f}M, vocab: {vocab_size}")

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)

    bpe = BPE().load('../data/bpe.json')
    prompt_tokens = bpe.encode("### 代码\ndef train(\n### 补全\n")
    prompt_t = torch.tensor([prompt_tokens], dtype=torch.long, device=device)

    batch_size = 8
    accum_steps = 4   # Equivalent to batch size 16 with one-quarter of the memory use.
    max_steps = 2000
    warmup = 300
    max_lr = 5e-4
    min_lr = 1e-4
    best_val = float('inf')
    t0 = time.time()

    for step in range(max_steps):
        lr = get_lr(step, warmup, max_steps, max_lr, min_lr)
        for g in opt.param_groups: g["lr"] = lr

        model.train()
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _micro in range(accum_steps):
            xs, ys = ds.sample_batch(cfg.seq_len, batch_size)
            x = torch.tensor(xs, dtype=torch.long, device=device)
            y = torch.tensor(ys, dtype=torch.long, device=device)
            _, loss = model(x, y)
            (loss / accum_steps).backward()
            total_loss += loss.item() / accum_steps
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss = type('L', (), {'item': lambda self: total_loss})()

        if step % 1000 == 0 and step > 0:
            torch.save(model.state_dict(), f'../ckpt_bpe_step{step}.pt')

        if step % 500 == 0 or step == max_steps - 1:
            elapsed = time.time() - t0
            model.eval()
            with torch.no_grad():
                xs_v, ys_v = ds.sample_batch(cfg.seq_len, batch_size)
                xv = torch.tensor(xs_v, dtype=torch.long, device=device)
                yv = torch.tensor(ys_v, dtype=torch.long, device=device)
                _, loss_v = model(xv, yv)
            val_loss = loss_v.item()
            if val_loss < best_val:
                best_val = val_loss
                torch.save(model.state_dict(), '../best_ckpt.pt')
                print(f"  ** new best val {best_val:.4f}, saved best_ckpt.pt")
            print(f"step {step:5d}  train {loss.item():.4f}  val {val_loss:.4f}  lr {lr:.2e}  ({elapsed:.0f}s)")

        if step % 1000 == 0 or step == max_steps - 1:
            model.eval()
            out = model.generate(prompt_t, max_new=60, temperature=0.5, top_k=20)
            print(f"  >>> {bpe.decode(out[0].tolist())[:200]}")

    torch.save(model.state_dict(), '../ckpt_bpe.pt')
    print(f"done in {time.time() - t0:.0f}s, saved ../ckpt_bpe.pt")

if __name__ == "__main__":
    main()
