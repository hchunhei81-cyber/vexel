import vexel
import re
from flask import Flask, request, jsonify, send_file
from bpe import BPE

app = Flask(__name__)
bpe = BPE().load('../data/bpe.json')

# 加载纯 Rust 引擎
rust_model = vexel.PyGptWeights('../data/vexel_weights.json')
print("✅ Pure Rust Inference Engine Loaded!")

@app.route('/')
def index():
    return send_file('chat.html')

@app.route('/chat', methods=['POST'])
def chat():
    prompt = request.json.get('prompt', '').strip()
    if not prompt:
        return jsonify({'response': '请输入内容'})
    
    full = f"### 指令\n{prompt}\n### 代码\n"
    tokens = bpe.encode(full)[-256:]
    
    # 多生成一点，保证代码完整
    for _ in range(120):
        data, rows, cols = rust_model.forward(tokens)
        # 贪心解码
        last_logits = data[-cols:]
        next_token = max(range(cols), key=lambda i: last_logits[i])
        tokens.append(next_token)
        # 遇到 eos token 终止 (你的 eos token id 可以通过 encode 看)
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
