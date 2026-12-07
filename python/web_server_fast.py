import vexel
import re
from flask import Flask, request, jsonify, send_file
from bpe import BPE

app = Flask(__name__)
bpe = BPE().load('../data/bpe.json')

# 加载带有 KV Cache 的纯 Rust 引擎
rust_model = vexel.PyGptWeights('../data/vexel_weights.json')
print("✅ KV Cache Rust Engine Loaded!")

@app.route('/')
def index():
    return send_file('chat.html')

@app.route('/chat', methods=['POST'])
def chat():
    prompt = request.json.get('prompt', '').strip()
    if not prompt:
        return jsonify({'response': '请输入内容'})
    
    # 1. 准备 prompt
    full = f"### 指令\n{prompt}\n### 代码\n"
    tokens = bpe.encode(full)[-200:] # 留点空间给生成
    
    # 2. 重置 Cache 并让 prompt 过一遍网络（Prefill 阶段）
    rust_model.reset_cache()
    for pos, t in enumerate(tokens):
        logits = rust_model.forward(t, pos)
    
    # 3. 自回归生成（每次只传 1 个 token）
    for _ in range(120):
        pos = len(tokens)
        if pos >= 256: break # 防止越界
        
        # 取最大 logit 的 token
        next_token = max(range(len(logits)), key=lambda i: logits[i])
        tokens.append(next_token)
        
        # 传给 Rust，只需传入刚生成的这一个 token 和当前位置
        logits = rust_model.forward(next_token, pos)
        
        # 检查 EOS
        if bpe.decode([next_token]) == "<eos>":
            break
            
    text = bpe.decode(tokens)
    response = text.split('### 代码')[-1].strip()
    if '###' in response: response = response.split('###')[0].strip()
    if '<eos>' in response: response = response.split('<eos>')[0].strip()
    
    response = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', response)
    return jsonify({'response': response})

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
