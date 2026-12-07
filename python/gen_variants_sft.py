import json, urllib.request, time, os, random

# 基础题组：包含相似但有区别的题目
topics = [
    # 递推与跳跃
    "实现斐波那契数列的第 n 项", 
    "实现带步长的递推数列（每次加 3 的斐波那契变体）",
    "使用递归计算阶乘",
    "使用迭代计算阶乘并处理大数",
    # 搜索与排序
    "实现二分查找（返回索引）",
    "实现二分查找（如果不存在则返回插入位置）",
    "实现带步长的二分查找",
    "实现快速排序（递归版）",
    "实现快速排序（非递归版）",
    # 数组与哈希
    "实现两数之和（返回两个数的索引）",
    "实现三数之和（返回所有不重复的三元组）",
    "寻找数组中的最大值和最小值",
    "寻找数组中第二大的数",
    # 字符串
    "判断字符串是否是回文（忽略大小写）",
    "判断字符串是否是回文（只考虑字母和数字）",
    "判断两个字符串是否是变位词",
    "实现字符串的反转（按单词反转）"
]

# 随机生成不同的函数名指令，强迫模型不背函数名
func_names = ["solve", "process", "find", "calc", "custom_func", "task_1", "run", "execute", "my_method", "helper"]

prompts = []
for t in topics:
    for _ in range(5): # 每个题目生成 5 个不同的变体
        fn = random.choice(func_names)
        prompts.append(f"写一个 Python 函数 `{fn}`，要求：{t}。")

OUT = '../data/code_variants_full.jsonl'
done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        try: done.add(json.loads(line)["instruction"])
        except: pass

todo = [p for p in prompts if p not in done]
print(f"需要生成: {len(todo)} 条变体指令")

def ask_qwen(prompt):
    data = json.dumps({
        "model": "qwen2.5-coder:14b",
        "messages": [{"role": "user", "content": prompt + "\n\n只输出纯代码，不要任何解释，不要 markdown 格式。"}],
        "stream": False,
        "options": {"temperature": 0.5, "num_ctx": 2048} # 调高温度，增加多样性
    }).encode()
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
