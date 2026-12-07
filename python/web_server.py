import torch
import re
from flask import Flask, request, jsonify, send_file
from train_torch import GPT, GPTConfig
from bpe import BPE

app = Flask(__name__)
bpe = BPE().load('../data/bpe.json')
cfg = GPTConfig(vocab=4000, seq_len=256, d_model=512, n_layers=8, n_heads=8)
model = GPT(cfg).to('mps')
model.load_state_dict(torch.load('../best_ckpt.pt', map_location='mps'))
model.eval()
print("✅ Model loaded from best_ckpt.pt")

@app.route('/')
def index():
    return send_file('chat.html')

@app.route('/chat', methods=['POST'])
def chat():
    prompt = request.json.get('prompt', '').strip()
    if not prompt:
        return jsonify({'response': '请输入内容'})
    
    # 关键修改：严格使用 SFT 时的格式
    full = f"### 指令\n{prompt}\n### 代码\n"
    tokens = bpe.encode(full)[-cfg.seq_len:]
    pt = torch.tensor([tokens], dtype=torch.long, device='mps')
    
    with torch.no_grad():
        out = model.generate(pt, max_new=120, temperature=0.3, top_k=50)
    
    text = bpe.decode(out[0].tolist())
    
    # 提取回答部分
    if '### 代码' in text:
        response = text.split('### 代码')[-1].strip()
    else:
        response = text
        
    # 截断掉模型可能自己生成的乱码或下一个 ###
    if '###' in response:
        response = response.split('###')[0].strip()
    if '<eos>' in response:
        response = response.split('<eos>')[0].strip()
        
    # 清理控制字符
    response = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', response)
    
    return jsonify({'response': response[:800]})

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
