import math
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizer import CharTokenizer
from data import load_text, train_val_split

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"device: {device}")

class GPTConfig:
    def __init__(self, vocab=65, seq_len=64, d_model=128, n_layers=4,
                 n_heads=4, ffn_mult=4, eps=1e-5):
        self.vocab = vocab
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ffn_mult = ffn_mult
        self.eps = eps

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # Causal mask.
        mask = torch.tril(torch.ones(cfg.seq_len, cfg.seq_len))
        self.register_buffer("mask", mask.view(1, 1, cfg.seq_len, cfg.seq_len))

    def forward(self, x):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(y)

class FFN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.ffn_mult * cfg.d_model)
        self.w2 = nn.Linear(cfg.ffn_mult * cfg.d_model, cfg.d_model)

    def forward(self, x):
        return self.w2(F.relu(self.w1(x)))

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=cfg.eps)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model, eps=cfg.eps)
        self.ffn = FFN(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_embed = nn.Embedding(cfg.vocab, cfg.d_model)
        self.pos_embed = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model, eps=cfg.eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_embed(idx) + self.pos_embed(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, self.cfg.vocab), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new, temperature=1.0, top_k=40):
        for _ in range(max_new):
            ctx = idx[:, -self.cfg.seq_len:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float('inf')
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
        return idx

def get_batch(ids, seq_len, batch_size):
    starts = [random.randint(0, len(ids) - seq_len - 1) for _ in range(batch_size)]
    xs = torch.tensor([ids[s:s+seq_len] for s in starts], dtype=torch.long, device=device)
    ys = torch.tensor([ids[s+1:s+seq_len+1] for s in starts], dtype=torch.long, device=device)
    return xs, ys

def main():
    text = load_text("../data/shakespeare.txt")
    tok = CharTokenizer(text)
    ids = tok.encode(text)
    train_ids, val_ids = train_val_split(ids)
    print(f"text: {len(text)}, vocab: {tok.vocab_size}, train: {len(train_ids)}, val: {len(val_ids)}")

    cfg = GPTConfig(vocab=tok.vocab_size, seq_len=64, d_model=128, n_layers=4, n_heads=4)
    model = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params/1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    prompt = tok.encode("ROMEO:")
    prompt_t = torch.tensor([prompt], dtype=torch.long, device=device)
    t0 = time.time()

    batch_size = 16

    for step in range(3000):
        model.train()
        xs, ys = get_batch(train_ids, cfg.seq_len, batch_size)
        logits, loss = model(xs, ys)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == 2999:
            model.eval()
            with torch.no_grad():
                xs_v, ys_v = get_batch(val_ids, cfg.seq_len, batch_size)
                _, loss_v = model(xs_v, ys_v)
            elapsed = time.time() - t0
            print(f"step {step:4d}  train {loss.item():.4f}  val {loss_v.item():.4f}  ({elapsed:.1f}s)")

        if step == 0 or step == 500 or step == 1000 or step == 2000 or step == 2999:
            model.eval()
            out = model.generate(prompt_t, max_new=80, temperature=0.8, top_k=40)
            print(f"  >>> {tok.decode(out[0].tolist())[:200]}")

    print(f"done in {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()
