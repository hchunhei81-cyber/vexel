import torch
from PIL import Image
import requests
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# 1. 加载模型（Mac 上走 MPS）
model_id = "Qwen/Qwen2-VL-2B-Instruct"
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="mps",  # 你的 M5 GPU
    trust_remote_code=True,
)
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

# 2. 准备图像和问题
image_url = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
image = Image.open(requests.get(image_url, stream=True).raw)

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "描述这张图片。"},
        ],
    }
]

# 3. 关键：processor 把图像和文本一起变成 token
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt",
).to("mps")

# 4. 打印一下 input_ids，看看图像 token 长什么样
print("input_ids shape:", inputs["input_ids"].shape)
print("前 50 个 token:", inputs["input_ids"][0][:50].tolist())
print("解码看看（跳过特殊 token）:", processor.tokenizer.decode(inputs["input_ids"][0][:50], skip_special_tokens=False))

# 5. 生成回答
with torch.no_grad():
    generated_ids = model.generate(**inputs, max_new_tokens=128)

# 6. 只解码新生成的部分
generated_ids_trimmed = [
    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
print("\n回答:", output_text[0])