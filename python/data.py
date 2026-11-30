import random

def load_text(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

def get_batch(ids, seq_len, batch_size=1):
    starts = [random.randint(0, len(ids) - seq_len - 1) for _ in range(batch_size)]
    xs = [ids[s:s + seq_len] for s in starts]
    ys = [ids[s + 1:s + seq_len + 1] for s in starts]
    return xs, ys

def train_val_split(ids, val_frac=0.1):
    n = len(ids)
    cut = int(n * (1 - val_frac))
    return ids[:cut], ids[cut:]
