from bpe import BPE

bpe = BPE().load('data/bpe.json')
print(f"vocab size: {len(bpe.vocab)}")

# Encode only small files; skip the 44 MB TinyStories file.
for name, path in [
    ('code_all', 'data/code_all.txt'),
    ('distill', 'data/distill/code_sft.txt'),
    ('knowledge', 'data/knowledge_sft.txt'),
]:
    with open(path) as f:
        text = f.read()
    ids = bpe.encode(text)
    out = f'data/{name}_bpe.txt'
    with open(out, 'w') as f:
        f.write(' '.join(map(str, ids)))
    print(f"{name}: {len(text)} chars -> {len(ids)} tokens -> {out}")

# Encode the first 2 million TinyStories characters; that is sufficient.
with open('data/tinystories.txt') as f:
    text = f.read()[:2_000_000]
ids = bpe.encode(text)
with open('data/tinystories_bpe.txt', 'w') as f:
    f.write(' '.join(map(str, ids)))
print(f"tinystories (first 2M): {len(text)} chars -> {len(ids)} tokens")
