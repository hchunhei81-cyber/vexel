import torch
from flask import Flask, request, jsonify, send_file
from train_torch import GPT, GPTConfig
from bpe import BPE

app = Flask(__name__)
bpe = BPE().load('../data/bpe.json')
cfg = GPTConfig(vocab=4000, seq_len=256, d_model=512, n_layers=8, n_heads=8)
model = GPT(cfg).to('mps')
model.load_state_dict(torch.load('../ckpt_bpe_step5000.pt', map_location='mps'))
model.eval()
print("model loaded")

@app.route('/')
def index():
    return send_file('chat.html')

@app.route('/chat', methods=['POST'])
def chat():
    prompt = request.json.get('prompt', '')
    if not prompt:
        return jsonify({'response': '请输入内容'})
    full = f"### 代码\n{prompt}\n### 补全\n"
    tokens = bpe.encode(full)[-cfg.seq_len:]
    pt = torch.tensor([tokens], dtype=torch.long, device='mps')
    with torch.no_grad():
        out = model.generate(pt, max_new=150, temperature=0.5, top_k=30)
    text = bpe.decode(out[0].tolist())
    response = text.split('### 补全')[-1].strip() if '### 补全' in text else text
    if '###' in response:
        response = response.split('###')[0].strip()
    return jsonify({'response': response[:500]})

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
