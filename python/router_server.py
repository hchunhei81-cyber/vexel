import os
import requests
import re
import vexel
from flask import Flask, request, jsonify, send_file
from bpe import BPE

app = Flask(__name__)
bpe = BPE().load('../data/bpe.json')

# 加载你手写的 29M 引擎
print("加载 29M Vexel 引擎...")
rust_model = vexel.PyGptWeights('../data/vexel_weights.json')
print("✅ 29M 引擎加载完毕！")

def ask_ollama(prompt):
    """调用本地的 3B 模型"""
    data = {
        "model": "my-3b-ai",
        "prompt": prompt,
        "stream": False
    }
    try:
        res = requests.post("http://localhost:11434/api/generate", json=data, timeout=60)
        return res.json().get("response", "3B 模型无响应")
    except Exception as e:
        return f"3B 模型调用失败: {e}"

def ask_29m_rust(prompt):
    """调用你手写的 29M Rust 引擎"""
    full = f"### 指令\n{prompt}\n### 代码\n"
    tokens = bpe.encode(full)[-200:]
    rust_model.reset_cache()
    
    # 预填充
    for pos, t in enumerate(tokens):
        logits = rust_model.forward(t, pos)
        
    # 生成
    for _ in range(100):
        pos = len(tokens)
        if pos >= 256: break
        next_token = max(range(len(logits)), key=lambda i: logits[i])
        tokens.append(next_token)
        logits = rust_model.forward(next_token, pos)
        if bpe.decode([next_token]) == "<eos>": break
        
    text = bpe.decode(tokens)
    return text.split('### 代码')[-1].strip()

@app.route('/')
def index():
    return send_file('chat.html')

@app.route('/chat', methods=['POST'])
def chat():
    prompt = request.json.get('prompt', '').strip()
    
    # 🚦 核心路由器：判断意图
    # 如果指令很短，且包含基础算法关键词，派给 29M
    short_code_keywords = ["python", "def ", "快排", "质数", "排序", "反转", "阶乘"]
    
    if any(kw in prompt.lower() for kw in short_code_keywords) and len(prompt) < 50:
        print(f"⚡ [Router] 派发给 29M Vexel 引擎: {prompt}")
        response = ask_29m_rust(prompt)
        source = "29M Rust Engine"
    else:
        print(f"🧠 [Router] 派发给 3B Ollama 模型: {prompt}")
        response = ask_ollama(prompt)
        source = "3B Phi-3 Model"
        
    return jsonify({'response': response, 'source': source})

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5001, debug=False)