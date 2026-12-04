from bpe import BPE

bpe = BPE().load('data/bpe.json')
print(f"vocab size: {len(bpe.vocab)}")

for name, path in [
    ('code_all', 'data/code_all.txt'),
    ('distill', 'data/distill/code_sft.txt'),
    ('tinystories', 'data/tinystories.txt'),
    ('knowledge', 'data/knowledge_sft.txt'),
]:
    with open(path) as f:
        text = f.read()
    ids = bpe.encode(text)
    out = f'data/{name}_bpe.txt'
    with open(out, 'w') as f:
        f.write(' '.join(map(str, ids)))
    print(f"{name}: {len(text)} chars -> {len(ids)} tokens -> {out}")
