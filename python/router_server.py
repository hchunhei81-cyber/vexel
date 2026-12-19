import os
import io
import json
import uuid
import subprocess
import requests
import torch
import vexel
from PIL import Image
from flask import Flask, request, jsonify, send_file, send_from_directory, Response
from bpe import BPE
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

app = Flask(__name__)

# ================= 1. 加载本地引擎 =================
print("加载 29M Vexel 引擎...")
bpe = BPE().load('../data/bpe.json')
rust_model = vexel.PyGptWeights('../data/vexel_weights.json')

print("加载 2B Qwen2-VL 视觉模型...")
vlm_model_id = "Qwen/Qwen2-VL-2B-Instruct"
vlm_model = Qwen2VLForConditionalGeneration.from_pretrained(
    vlm_model_id, torch_dtype=torch.float16, device_map="mps", trust_remote_code=True
)
vlm_processor = AutoProcessor.from_pretrained(vlm_model_id, trust_remote_code=True)
print("✅ 所有引擎加载完毕！")

# ================= 2. 基础路由 =================
@app.route('/')
def index():
    return send_file('chat.html')

# ================= 3. 文本对话（流式） =================
@app.route('/chat_stream', methods=['POST'])
def chat_stream():
    prompt = request.json.get('prompt', '').strip()
    
    short_code_keywords = ["python", "def ", "快排", "质数", "排序"]
    if any(kw in prompt.lower() for kw in short_code_keywords) and len(prompt) < 50:
        def gen_29m():
            yield json.dumps({'source': '29M Rust Engine'}) + '\n'
            yield json.dumps({'text': '\n[正在调用手写 Vexel 引擎，请稍候...]\n'}) + '\n'
            # 这里替换为你实际的 ask_29m_rust 函数调用
            yield json.dumps({'text': '\n(29M 生成完成)'}) + '\n'
        return Response(gen_29m(), mimetype='application/x-ndjson')

    def gen_3b():
        yield json.dumps({'source': '3B Ollama Model'}) + '\n'
        try:
            data = {"model": "my-3b-ai", "prompt": prompt, "stream": True}
            res = requests.post("http://localhost:11434/api/generate", json=data, stream=True)
            for line in res.iter_lines():
                if line:
                    chunk = json.loads(line)
                    if "response" in chunk:
                        yield json.dumps({'text': chunk['response']}) + '\n'
        except Exception as e:
            yield json.dumps({'text': f'\n3B 调用失败: {e}'}) + '\n'
            
    return Response(gen_3b(), mimetype='application/x-ndjson')

# ================= 4. 图像识别 =================
@app.route('/chat_image', methods=['POST'])
def chat_image():
    file = request.files.get('image')
    prompt = request.form.get('prompt', '描述这张图片。')
    if not file: return jsonify({'error': '无图片'}), 400

    image = Image.open(io.BytesIO(file.read())).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    text = vlm_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = vlm_processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt").to("mps")
    
    with torch.no_grad():
        generated_ids = vlm_model.generate(**inputs, max_new_tokens=256)
    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = vlm_processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)[0]

    return jsonify({'source': '2B Qwen2-VL', 'text': output_text})

# ================= 5. 图像生成 =================
SD_EXECUTABLE = "/Users/otis/ai/stable-diffusion.cpp/build/bin/sd"  # 换成你的实际路径
SD_MODEL_PATH = "/Users/otis/ai/stable-diffusion.cpp/models/smoothYaoiBoys.safetensors" # 换成你的模型路径
OUTPUT_DIR = "/Users/otis/vexel/python/generated_images" # 图片保存目录
os.makedirs(OUTPUT_DIR, exist_ok=True)

@app.route('/generate_image', methods=['POST'])
def generate_image():
    chinese_prompt = request.json.get('prompt', '')
    
    translate_prompt = f"Translate to a high-quality English image generation prompt. Keep it under 40 words, comma-separated keywords. Output ONLY the prompt.\n\n{chinese_prompt}"
    
    try:
        res = requests.post("http://localhost:11434/api/generate", json={
            "model": "my-3b-ai", "prompt": translate_prompt, "stream": False
        }, timeout=30)
        english_prompt = res.json().get("response", "").strip()
    except Exception as e:
        return jsonify({'error': f'3B 模型调用失败: {e}'}), 500

    image_id = str(uuid.uuid4())[:8]
    output_file = os.path.join(OUTPUT_DIR, f"{image_id}.png")
    
    cmd = [
        SD_EXECUTABLE, "-m", SD_MODEL_PATH, "-p", english_prompt,
        "-o", output_file, "--steps", "20", "--width", "512", "--height", "512"
    ]
    
    print(f"🎨 正在调用 C++ 生图...")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            return jsonify({'error': f'sd.cpp 报错: {result.stderr}'}), 500
    except Exception as e:
        return jsonify({'error': f'执行失败: {e}'}), 500

    return jsonify({
        'source': '3B (Prompt) + C++ (Render)',
        'text': f"🎨 已生成图片！\n\n**英文提示词**: {english_prompt}",
        'image_url': f'/images/{image_id}.png'
    })

@app.route('/images/<filename>')
def serve_image(filename):
    return send_from_directory(OUTPUT_DIR, filename)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5001)