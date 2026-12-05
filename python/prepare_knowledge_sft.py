import json

with open('data/knowledge_qwen.jsonl') as f, open('data/knowledge_sft.jsonl', 'w') as out:
    n = 0
    for line in f:
        d = json.loads(line)
        # Use a consistent format: question + answer + EOS.
        text = f"### 问题\n{d['prompt']}\n\n### 回答\n{d['response']}\n<eos>"
        out.write(json.dumps({"text": text, "domain": d["domain"]}, ensure_ascii=False) + "\n")
        n += 1
print(f"wrote {n} SFT samples")
