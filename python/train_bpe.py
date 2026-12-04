from bpe import BPE

# 混合语料：代码 + 小故事 + 知识
text = ""
for path in ['data/code_all.txt', 'data/tinystories.txt', 'data/knowledge_sft.txt']:
    with open(path) as f:
        t = f.read()
    text += t
    print(f"{path}: {len(t)} chars")

# 太大，取前 5M 字符训 BPE 就够
text = text[:5_000_000]
print(f"training BPE on {len(text)} chars")

bpe = BPE()
bpe.train(text, vocab_size=4000, verbose=True)
bpe.save('data/bpe.json')
print("saved to data/bpe.json")

# 测试 encode/decode
for s in ["def train(", "空气动力学", "Once upon a time"]:
    ids = bpe.encode(s)
    print(f"{s!r} -> {len(ids)} tokens -> {bpe.decode(ids)!r}")
