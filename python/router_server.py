import os, io, json, uuid, time, subprocess, requests, torch, vexel
from PIL import Image
from flask import Flask, request, jsonify, send_file, send_from_directory, Response
from bpe import BPE
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

app = Flask(__name__)
bpe = BPE().load('../data/bpe.json')
rust_model = vexel.PyGptWeights('../data/vexel_weights.json')

print("加载 Qwen2-VL-2B...")
vlm_id = "Qwen/Qwen2-VL-2B-Instruct"
vlm_model = Qwen2VLForConditionalGeneration.from_pretrained(
    vlm_id, torch_dtype=torch.float16, device_map="mps", trust_remote_code=True)
vlm_processor = AutoProcessor.from_pretrained(vlm_id, trust_remote_code=True)

SD_EXEC = "/Users/otis/stable-diffusion.cpp/build/bin/sd"
SD_MODEL = "/Users/otis/stable-diffusion.cpp/models/sd-v1-5.safetensors"
OUT_DIR = "/Users/otis/vexel/python/generated_images"
os.makedirs(OUT_DIR, exist_ok=True)

# ============ 会话状态 ============
SESSIONS = {}
# 结构: { session_id: { "history": [ {"role": "user"/"assistant", "content": "..."} ],
#                      "last_image": "xxx.png",
#                      "last_vlm_desc": "..." } }

def get_session():
    sid = request.cookies.get('sid') or request.json.get('sid') if request.is_json else request.form.get('sid')
    if not sid:
        sid = str(uuid.uuid4())[:8]
    if sid not in SESSIONS:
        SESSIONS[sid] = {"history": [], "last_image": None, "last_vlm_desc": None}
    return sid, SESSIONS[sid]

# ============ 引擎调用 ============
def ask_29m(prompt):
    full = f"### 指令\n{prompt}\n### 代码\n"
    tokens = bpe.encode(full)[-200:]
    rust_model.reset_cache()
    for pos, t in enumerate(tokens):
        logits = rust_model.forward(t, pos)
    for _ in range(100):
        pos = len(tokens)
        if pos >= 256: break
        nxt = max(range(len(logits)), key=lambda i: logits[i])
        tokens.append(nxt)
        logits = rust_model.forward(nxt, pos)
        if bpe.decode([nxt]) == "<eos>": break
    text = bpe.decode(tokens)
    return text.split('### 代码')[-1].strip()

def ask_3b(prompt):
    try:
        r = requests.post("http://localhost:11434/api/generate",
                          json={"model": "my-3b-ai", "prompt": prompt, "stream": False},
                          timeout=120)
        return r.json().get("response", "")
    except Exception as e:
        return f"3B 调用失败: {e}"

def ask_vlm(image_bytes, prompt):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": prompt}]}]
    text = vlm_processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    imgs, vids = process_vision_info(msgs)
    inputs = vlm_processor(text=[text], images=imgs, videos=vids, return_tensors="pt").to("mps")
    with torch.no_grad():
        out = vlm_model.generate(**inputs, max_new_tokens=256)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
    return vlm_processor.batch_decode(trimmed, skip_special_tokens=True)[0]

def generate_image(english_prompt):
    img_id = str(uuid.uuid4())[:8]
    out_file = os.path.join(OUT_DIR, f"{img_id}.png")
    cmd = [SD_EXEC, "-m", SD_MODEL, "-p", english_prompt, "-o", out_file,
           "--steps", "20", "--width", "512", "--height", "512"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        return None, r.stderr
    return img_id, None

# ============ 意图判断 ============
def classify_intent(prompt, session):
    p = prompt.lower()
    # 1. 生图意图
    if any(k in p for k in ["画", "生成图", "来一张", "draw", "generate image", "paint"]):
        return "image_gen"
    # 2. 引用上一张图
    if session["last_image"] and any(k in p for k in ["刚才那", "上一张", "把它改成", "继续修改"]):
        return "image_edit"
    # 3. 简单代码（交给 29M）
    if any(k in p for k in ["python", "def ", "快排", "质数", "排序"]) and len(prompt) < 50:
        return "code_29m"
    # 4. 默认 3B
    return "chat_3b"

# ============ 路由 ============
@app.route('/')
def index():
    sid = str(uuid.uuid4())[:8]
    SESSIONS[sid] = {"history": [], "last_image": None, "last_vlm_desc": None}
    resp = app.make_response(send_file('chat.html'))
    resp.set_cookie('sid', sid)
    return resp

@app.route('/chat', methods=['POST'])
def chat():
    sid = request.cookies.get('sid') or request.json.get('sid')
    if sid not in SESSIONS:
        SESSIONS[sid] = {"history": [], "last_image": None, "last_vlm_desc": None}
    session = SESSIONS[sid]
    prompt = request.json.get('prompt', '').strip()
    intent = classify_intent(prompt, session)

    if intent == "image_gen":
        # 3B 写 prompt → SD 生成
        translate = f"Translate to high-quality English image generation prompt, comma-separated keywords, under 40 words. Output ONLY the prompt.\n\n{prompt}"
        en_prompt = ask_3b(translate).strip()
        img_id, err = generate_image(en_prompt)
        if err:
            return jsonify({'source': 'SD Error', 'text': err})
        session["last_image"] = f"{img_id}.png"
        session["history"].append({"role": "user", "content": prompt})
        session["history"].append({"role": "assistant", "content": f"[生成图片 {img_id}] prompt={en_prompt}"})
        return jsonify({
            'source': '3B + SD',
            'text': f"🎨 生图完成\n英文提示词：{en_prompt}",
            'image_url': f'/images/{img_id}.png'
        })

    if intent == "image_edit":
        # 引用上一张图 → 用 3B 改写 prompt 再生成
        en_prompt = ask_3b(f"Based on this previous prompt, modify it per user request. Output ONLY the new prompt.\nPrevious: {session['history'][-1]['content']}\nUser request: {prompt}")
        img_id, err = generate_image(en_prompt.strip())
        if err: return jsonify({'source': 'SD Error', 'text': err})
        session["last_image"] = f"{img_id}.png"
        return jsonify({
            'source': '3B + SD (edit)',
            'text': f"🎨 已基于上一张图修改\n新提示词：{en_prompt.strip()}",
            'image_url': f'/images/{img_id}.png'
        })

    if intent == "code_29m":
        out = ask_29m(prompt)
        session["history"].append({"role": "user", "content": prompt})
        session["history"].append({"role": "assistant", "content": out})
        return jsonify({'source': '29M Rust Engine', 'text': out})

    # 默认 3B，带上上下文
    ctx = ""
    for h in session["history"][-4:]:
        ctx += f"{h['role']}: {h['content']}\n"
    full_prompt = f"{ctx}user: {prompt}\nassistant:"
    out = ask_3b(full_prompt)
    session["history"].append({"role": "user", "content": prompt})
    session["history"].append({"role": "assistant", "content": out})
    return jsonify({'source': '3B Ollama', 'text': out})

@app.route('/chat_image', methods=['POST'])
def chat_image():
    sid = request.cookies.get('sid') or request.form.get('sid')
    if sid not in SESSIONS:
        SESSIONS[sid] = {"history": [], "last_image": None, "last_vlm_desc": None}
    session = SESSIONS[sid]
    file = request.files.get('image')
    prompt = request.form.get('prompt', '描述这张图片。')
    if not file: return jsonify({'error': '无图片'}), 400

    desc = ask_vlm(file.read(), prompt)
    session["last_vlm_desc"] = desc
    session["history"].append({"role": "user", "content": f"[图片] {prompt}"})
    session["history"].append({"role": "assistant", "content": desc})
    return jsonify({'source': '2B Qwen2-VL', 'text': desc})

@app.route('/images/<filename>')
def serve_image(filename):
    return send_from_directory(OUT_DIR, filename)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5001)