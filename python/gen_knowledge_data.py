import json, requests, time, os

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b-instruct" 
OUT = "data/knowledge_qwen.jsonl"
BATCH_SIZE = 200 

prompts = json.load(open('data/knowledge_prompts.json'))
done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        try: done.add(json.loads(line)["prompt"])
        except: pass

todo = [p for p in prompts if p["prompt"] not in done]
print(f"total: {len(prompts)}, done: {len(done)}, todo: {len(todo)}")

batch = todo[:BATCH_SIZE]
t0 = time.time()
with open(OUT, "a", encoding="utf-8") as f:
    for i, p in enumerate(batch):
        try:
            r = requests.post(OLLAMA_URL, json={
                "model": MODEL,
                "messages": [{"role": "user", "content": p["prompt"]}],
                "stream": False,
                "options": {"temperature": 0.3, "num_ctx": 2048}                   # Reduce the value to 2048.
            }, timeout=300)
            data = r.json()
            if "message" not in data:
                print(f"[{i+1}] no message: {data}")
                continue
            resp = data["message"]["content"]
            f.write(json.dumps({**p, "response": resp}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i+1}/{len(batch)}] {p['domain']}  len={len(resp)}")
        except Exception as e:
            print(f"[{i+1}] failed: {e}")
        time.sleep(0.1)
print(f"done, total: {len(done) + len(batch)}")
