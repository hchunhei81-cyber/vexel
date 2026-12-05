import random

class MixedDataset:
    def __init__(self, paths_weights):
        from tokenizer import CharTokenizer
        all_text = ""
        for path, _ in paths_weights:
            try:
                with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                    all_text += f.read()
            except FileNotFoundError:
                pass
        self.tok = CharTokenizer(all_text)
        print(f"vocab size: {self.tok.vocab_size}")

        self.datasets = []
        for path, weight in paths_weights:
            try:
                with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                    ids = self.tok.encode(f.read())
                if len(ids) > 100:
                    self.datasets.append((ids, weight, path))
                    print(f"  loaded {path}: {len(ids)} tokens, weight={weight}")
            except FileNotFoundError:
                pass

        if not self.datasets:
            raise ValueError("no data loaded")
        self.total_weight = sum(w for _, w, _ in self.datasets)

    def sample_batch(self, seq_len, batch_size):
        xs, ys = [], []
        for _ in range(batch_size):
            # Select a dataset according to its weight.
            r = random.random() * self.total_weight
            acc = 0.0
            chosen = self.datasets[0][0]
            for ids, w, _ in self.datasets:
                acc += w
                if r <= acc:
                    chosen = ids
                    break
            # Randomly select a sequence of length seq_len + 1.
            start = random.randint(0, len(chosen) - seq_len - 2)
            chunk = chosen[start:start + seq_len + 1]
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        return xs, ys
