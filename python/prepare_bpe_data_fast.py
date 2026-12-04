from bpe import BPE

bpe = BPE().load('data/bpe.json')
print(f"vocab size: {len(bpe.vocab)}")

# 只编码小文件，跳过 44M 的 tinystories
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

# tinystories 取前 2M 字符编码，够用
with open('data/tinystories.txt') as f:
    text = f.read()[:2_000_000]
ids = bpe.encode(text)
with open('data/tinystories_bpe.txt', 'w') as f:
    f.write(' '.join(map(str, ids)))
print(f"tinystories (first 2M): {len(text)} chars -> {len(ids)} tokens")
