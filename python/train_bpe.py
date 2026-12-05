from bpe import BPE

# Mixed corpus: code, short stories, and knowledge.
text = ""
for path in ['data/code_all.txt', 'data/tinystories.txt', 'data/knowledge_sft.txt']:
    with open(path) as f:
        t = f.read()
    text += t
    print(f"{path}: {len(t)} chars")

# The corpus is large; the first 5 million characters are enough to train BPE.
text = text[:5_000_000]
print(f"training BPE on {len(text)} chars")

bpe = BPE()
bpe.train(text, vocab_size=4000, verbose=True)
bpe.save('data/bpe.json')
print("saved to data/bpe.json")

# Test encoding and decoding.
for s in ["def train(", "空气动力学", "Once upon a time"]:
    ids = bpe.encode(s)
    print(f"{s!r} -> {len(ids)} tokens -> {bpe.decode(ids)!r}")
