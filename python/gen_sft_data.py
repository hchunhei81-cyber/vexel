import json, urllib.request, time, os, random
topics = ["判断一个数是否是质数", "实现二分查找", "反转一个字符串", "计算斐波那契数列", "判断两个字符串是否是变位词", "实现快速排序", "实现冒泡排序", "计算阶乘", "判断回文字符串", "实现插入排序"]
prefixes = ["写一个 Python 函数，", "请用 Python 实现：", "帮我写一段 Python 代码，"]
prompts = [f"{random.choice(prefixes)}{t}。" for t in topics for _ in range(7)]
with open('../data/HumanEval.jsonl') as f:
    for line in f: prompts.append(json.loads(line)['prompt'])
OUT = '../data/code_instruction_full.jsonl'
done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        try: done.add(json.loads(line)["instruction"])
        except: pass
todo = [p for p in prompts if p not in done][:200]
print(f"需要生成: {len(todo)} 条")
def ask_qwen(prompt):
    data = json.dumps({"model": "qwen2.5-coder:14b", "messages": [{"role": "user", "content": prompt + "\n\n只输出代码，不要解释，不要 markdown 格式。"}], "stream": False, "options": {"temperature": 0.3, "num_ctx": 2048}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/chat", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r: return json.loads(r.read())["message"]["content"]
with open(OUT, "a") as f:
    for i, p in enumerate(todo):
        try:
            resp = ask_qwen(p)
            f.write(json.dumps({"instruction": p, "output": resp}, ensure_ascii=False) + "\n")
            f.flush()
            if (i+1) % 10 == 0: print(f"[{i+1}/{len(todo)}] 完成")
        except Exception as e: print(f"[{i+1}] 失败: {e}")
        time.sleep(0.1)
