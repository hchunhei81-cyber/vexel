import torch
import re
from flask import Flask, request, jsonify, send_file
from train_torch import GPT, GPTConfig
from bpe import BPE

app = Flask(__name__)

# 加载 BPE 和 29M 模型配置
bpe = BPE().load('../data/bpe.json')
cfg = GPTConfig(vocab=4000, seq_len=256, d_model=512, n_layers=8, n_heads=8)
model = GPT(cfg).to('mps')

# 强制加载 best_ckpt.pt
ckpt_path = '../best_ckpt.pt'
model.load_state_dict(torch.load(ckpt_path, map_location='mps'))
model.eval()
print(f"✅ Model loaded successfully from {ckpt_path} (29M params)")

@app.route('/')
def index():
    return send_file('chat.html')

@app.route('/chat', methods=['POST'])
def chat():
    prompt = request.json.get('prompt', '')
    if not prompt:
        return jsonify({'response': '请输入内容'})
    
    # 包装成训练时的格式
    full = f"### 代码\n{prompt}\n### 补全\n"
    tokens = bpe.encode(full)[-cfg.seq_len:]
    pt = torch.tensor([tokens], dtype=torch.long, device='mps')
    
    with torch.no_grad():
        # top_k 设为 50 避免空张量报错
        out = model.generate(pt, max_new=100, temperature=0.5, top_k=50)
    
    text = bpe.decode(out[0].tolist())
    
    # 截取补全部分
    if '### 补全' in text:
        response = text.split('### 补全')[-1].strip()
    else:
        response = text
    
    # 截断到下一个 ### 或 <eos>
    if '###' in response:
        response = response.split('###')[0].strip()
    if '<eos>' in response:
        response = response.split('<eos>')[0].strip()
        
    # 清理控制字符
    response = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', response)
    
    return jsonify({'response': response[:500]})

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
