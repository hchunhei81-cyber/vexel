from collections import Counter
import json

class BPE:
    def __init__(self):
        self.merges = {}      # (a, b) -> new_id
        self.vocab = {}       # id -> bytes
        self.inv_vocab = {}   # bytes -> id

    def _init_vocab(self, text):
        # Start with bytes: 256 base tokens.
        ids = list(text.encode('utf-8'))
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.inv_vocab = {bytes([i]): i for i in range(256)}
        return ids

    def _get_pairs(self, ids):
        return Counter(zip(ids, ids[1:]))

    def train(self, text, vocab_size=8000, verbose=True):
        ids = self._init_vocab(text)
        target_merges = vocab_size - 256

        for step in range(target_merges):
            pairs = self._get_pairs(ids)
            if not pairs:
                break
            best_pair = max(pairs, key=pairs.get)
            new_id = 256 + step

            # Merge pairs.
            a, b = best_pair
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
            self.inv_vocab[self.vocab[new_id]] = new_id

            # Rewrite token IDs.
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == a and ids[i+1] == b:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids

            if verbose and (step + 1) % 500 == 0:
                print(f"  merge {step+1}/{target_merges}: {self.vocab[new_id]!r} (freq={pairs[best_pair]})")

        if verbose:
            print(f"final vocab size: {len(self.vocab)}")
        return self

    def encode(self, text):
        ids = list(text.encode('utf-8'))
        while True:
            pairs = set(zip(ids, ids[1:]))
            # Find the earliest mergeable pair in merge order.
            candidates = [(self.merges[p], p) for p in pairs if p in self.merges]
            if not candidates:
                break
            new_id, (a, b) = min(candidates)
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == a and ids[i+1] == b:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
        return ids

    def decode(self, ids):
        return b''.join(self.vocab[i] for i in ids).decode('utf-8', errors='replace')

    def save(self, path):
        with open(path, 'w') as f:
            json.dump({
                "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
                "vocab_size": len(self.vocab),
            }, f)

    def load(self, path):
        with open(path) as f:
            d = json.load(f)
        self.merges = {(a, b): new_id for a, b, new_id in d["merges"]}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.inv_vocab = {bytes([i]): i for i in range(256)}
        for (a, b), new_id in self.merges.items():
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
            self.inv_vocab[self.vocab[new_id]] = new_id
        return self