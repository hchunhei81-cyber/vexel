import math
import random
import time
import torch
import torch.nn.functional as F
from train_torch import GPT, GPTConfig
from data_mix import MixedDataset

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def get_lr(step, warmup_steps, max_steps, max_lr, min_lr):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))

def main():
    # Data mixture: Shakespeare 60%, Chinese text 30%, and code 10%.
    data_paths = [
        ("../data/code_all.txt", 0.4),
        ("../data/distill/code_sft.txt", 0.4),
        ("../data/tinystories.txt", 0.1),
        ("../data/knowledge_sft.txt", 0.1),
    ]
    ds = MixedDataset(data_paths)
    tok = ds.tok

    cfg = GPTConfig(
        vocab=tok.vocab_size,
        seq_len=256,
        d_model=256,
        n_layers=6,
        n_heads=8,
        ffn_mult=4,
    )
    print(f"config: {cfg.__dict__}")

    random.seed(42)
    model = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params/1e6:.2f}M")

    # Separate parameter groups: do not apply weight decay to biases or LayerNorm parameters.
    decay_params = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay_params = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": 0.1},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=1e-3, betas=(0.9, 0.95))

    batch_size = 8
    max_steps = 4000
    warmup_steps = 300
    max_lr = 1e-3
    min_lr = 1e-4
    grad_clip = 1.0

    prompt = tok.encode("### 代码\ndef train(\n### 补全\n")
    prompt_t = torch.tensor([prompt], dtype=torch.long, device=device)
    t0 = time.time()

    for step in range(max_steps):
        # lr schedule
        lr = get_lr(step, warmup_steps, max_steps, max_lr, min_lr)
        for g in opt.param_groups:
            g["lr"] = lr

        model.train()
        xs, ys = ds.sample_batch(cfg.seq_len, batch_size)
        x = torch.tensor(xs, dtype=torch.long, device=device)
        y = torch.tensor(ys, dtype=torch.long, device=device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        if step % 500 == 0 or step == max_steps - 1:
            elapsed = time.time() - t0
            # val
            model.eval()
            with torch.no_grad():
                xs_v, ys_v = ds.sample_batch(cfg.seq_len, batch_size)
                xv = torch.tensor(xs_v, dtype=torch.long, device=device)
                yv = torch.tensor(ys_v, dtype=torch.long, device=device)
                _, loss_v = model(xv, yv)
            print(f"step {step:5d}  train {loss.item():.4f}  val {loss_v.item():.4f}  lr {lr:.2e}  ({elapsed:.0f}s)")

        if step % 1000 == 0 and step > 0:
            torch.save(model.state_dict(), f'ckpt_v2_step{step}.pt')

        if step % 2000 == 0 or step == max_steps - 1:
            model.eval()
            out = model.generate(prompt_t, max_new=120, temperature=0.8, top_k=40)
            print(f"  >>> {tok.decode(out[0].tolist())[:200]}")

    torch.save(model.state_dict(), 'ckpt_v2_final.pt')
    print(f"done in {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
