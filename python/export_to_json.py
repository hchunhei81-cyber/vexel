import torch, json

ckpt = torch.load('../ckpt_bpe_step5000.pt', map_location='cpu')
weights = {}
total_params = 0
for k, v in ckpt.items():
    if 'mask' in k:
        continue
    weights[k] = v.tolist() if v.dim() == 2 else [[x] for x in v.tolist()]
    total_params += v.numel()
print(f"exported {len(weights)} tensors, {total_params/1e6:.2f}M params")

# Export the configuration as well.
cfg = {
    "vocab_size": 4000,
    "seq_len": 256,
    "d_model": 256,
    "n_layers": 6,
    "n_heads": 8,
    "ffn_mult": 4,
    "eps": 1e-5,
}
json.dump({"config": cfg, "weights": weights}, open('../data/vexel_weights.json', 'w'))
print("saved to data/vexel_weights.json")

# Inspect the key names.
for k in list(weights.keys())[:10]:
    print(f"  {k}: {len(weights[k])} rows")
