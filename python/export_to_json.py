import torch, json

# 这里用最新 SFT 后的 best_ckpt.pt
ckpt = torch.load('../best_ckpt.pt', map_location='cpu')
weights = {}
total_params = 0
for k, v in ckpt.items():
    if 'mask' in k:
        continue
    weights[k] = v.tolist() if v.dim() == 2 else [[x] for x in v.tolist()]
    total_params += v.numel()
print(f"exported {len(weights)} tensors, {total_params/1e6:.2f}M params")

cfg = {
    "vocab_size": 4000,
    "seq_len": 256,
    "d_model": 512,
    "n_layers": 8,
    "n_heads": 8,
    "ffn_mult": 4,
    "eps": 1e-5,
}
json.dump({"config": cfg, "weights": weights}, open('../data/vexel_weights.json', 'w'))
print("saved to data/vexel_weights.json")
