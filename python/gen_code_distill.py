import json, requests, time, os, random

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5-coder:14b"   # You have this model; it is stronger than 7B.
OUT = "data/distill/code_qwen.jsonl"
BATCH_SIZE = 50

# Sample prompts from HumanEval as seeds.
seeds = []
with open('data/HumanEval.jsonl') as f:
    for line in f:
        ex = json.loads(line)
        seeds.append(ex['prompt'])

# Add some general programming problems.
extra = [
    "写一个 Python 函数，判断一个字符串是否是回文。",
    "写一个 Python 函数，计算斐波那契数列的第 n 项（用迭代）。",
    "写一个 Python 函数，判断一个数是否是质数。",
    "写一个 Python 函数，实现二分查找。",
    "写一个 Python 函数，反转一个链表。",
    "写一个 Python 函数，判断两个字符串是否是变位词。",
    "写一个 Python 函数，找出列表中的最大值和最小值。",
    "写一个 Python 函数，实现冒泡排序。",
    "写一个 Python 函数，计算字符串中每个字符出现的次数。",
    "写一个 Python 函数，判断一个数是否是 2 的幂。",
]
for e in extra:
    seeds.append(e)

random.seed(42)
random.shuffle(seeds)

done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        try: done.add(json.loads(line)["prompt"])
        except: pass

todo = [s for s in seeds if s not in done]
print(f"total seeds: {len(seeds)}, done: {len(done)}, todo: {len(todo)}")

batch = todo[:BATCH_SIZE]
t0 = time.time()
with open(OUT, "a", encoding="utf-8") as f:
    for i, prompt in enumerate(batch):
        try:
            r = requests.post(OLLAMA_URL, json={
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt + "\n\n只输出代码，不要解释。"}],
                "stream": False,
                "options": {"temperature": 0.2, "num_ctx": 2048}
            }, timeout=600)
            data = r.json()
            if "message" not in data:
                print(f"[{i+1}] no message: {data}")
                continue
            resp = data["message"]["content"]
            f.write(json.dumps({"prompt": prompt, "response": resp}, ensure_ascii=False) + "\n")
            f.flush()
            if (i+1) % 5 == 0:
                elapsed = time.time() - t0
                print(f"[{i+1}/{len(batch)}]  ({elapsed:.0f}s, {elapsed/(i+1):.1f}s/条)")
        except Exception as e:
            print(f"[{i+1}] failed: {e}")
        time.sleep(0.1)
print(f"batch done, total: {len(done) + len(batch)}")
