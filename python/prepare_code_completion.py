import random

random.seed(42)

def make_completion_samples(text, window=128, stride=64):
    """每 stride 个字符切一个 (prefix, suffix) 对"""
    samples = []
    for i in range(0, len(text) - window - 1, stride):
        prefix = text[i:i+window]
        suffix = text[i+window:i+window+window]
        if len(suffix) < 20: continue
        samples.append(f"### 代码\n{prefix}\n### 补全\n{suffix}\n<eos>\n\n")
    return samples

for name in ['local', 'github']:
    with open(f'data/code/{name}.txt') as f:
        text = f.read()
    samples = make_completion_samples(text)
    random.shuffle(samples)
    # Take the first 2,000 entries to keep the file size manageable.
    samples = samples[:2000]
    with open(f'data/code_{name}_completion.txt', 'w') as out:
        out.write('\n'.join(samples))
    print(f"{name}: {len(samples)} samples, {sum(len(s) for s in samples)} chars")
