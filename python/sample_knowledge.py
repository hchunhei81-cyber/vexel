import json, glob, random
from collections import defaultdict

import re

def is_valid_leaf(leaf):
    if len(leaf) < 3: return False
    if re.match(r'^[A-Z]+-?\d+$', leaf): return False
    if re.match(r'^[\d\.\-]+$', leaf): return False
    if re.match(r'^[a-zA-Z]\s*=', leaf): return False
    return True

import re

def is_valid_leaf(leaf):
    if len(leaf) < 3: return False
    if re.match(r'^[A-Z]+-?\d+$', leaf): return False
    if re.match(r'^[\d\.\-]+$', leaf): return False
    if re.match(r'^[a-zA-Z]\s*=', leaf): return False
    return True

def walk(obj, path, out):
    if isinstance(obj, dict):
        for k, v in obj.items(): walk(v, path + [k], out)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, str): out.append((path, item))
            else: walk(item, path, out)
    elif isinstance(obj, str): out.append((path, obj))

PER_FILE = 20
by_file = {}
for f in sorted(glob.glob('data/knowledge/*.json')):
    try:
        data = json.load(open(f))
        leaves = []
        walk(data, [], leaves)
        if leaves: by_file[f] = [(p, l) for p, l in leaves if is_valid_leaf(l)]
    except Exception as e:
        print(f'skip {f}: {e}')

random.seed(42)
selected = []
for f, leaves in by_file.items():
    by_sub = defaultdict(list)
    for path, leaf in leaves:
        sub = path[1] if len(path) > 1 else (path[0] if path else 'root')
        by_sub[sub].append((path, leaf))
    per_sub = max(1, PER_FILE // max(1, len(by_sub)))
    for sub, items in by_sub.items():
        k = min(per_sub, len(items))
        for path, leaf in random.sample(items, k):
            selected.append((f, path, leaf))

print(f'selected {len(selected)} leaves from {len(by_file)} files')

prompts = []
for f, path, leaf in selected:
    domain = f.split('/')[-1].replace('.json', '')
    topic = ' → '.join(path[1:]) + f' → {leaf}'
    prompts.append({
        'type': 'leaf',
        'domain': domain,
        'source_file': f.split('/')[-1],
        'prompt': f'请系统讲解「{leaf}」，所属领域：{topic}。要求：定义、原理、关键性质、典型应用。用中文，300-800字。'
    })

json.dump(prompts, open('data/knowledge_prompts.json', 'w'), ensure_ascii=False, indent=2)
print(f'wrote {len(prompts)} prompts to data/knowledge_prompts.json')
