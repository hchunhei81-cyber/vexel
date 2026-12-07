# Vexel

Vexel is a small, from-scratch language-model learning project implemented across Rust and Python.

It combines:

- a minimal 2D tensor engine and reverse-mode automatic differentiation in Rust;
- PyO3 bindings that expose tensors and a tape-based autograd system to Python;
- a character-level GPT implementation in Rust-compatible Python interfaces;
- PyTorch GPT implementations for practical training and generation;
- byte-pair encoding (BPE), mixed-domain datasets, checkpoint conversion, and Rust-side inference;
- a small Flask and HTML chat demo for code completion.

The project is designed for learning and experimentation rather than as a production inference framework. It intentionally keeps tensor shapes, broadcasting, parameter layouts, and training paths explicit and easy to inspect.

## Languages

- [English README](README.md)
- [中文说明](README.zh.md)

## Project status

- **Rust core:** usable 2D tensor operations, autograd, and a Rust GPT forward pass.
- **Python bindings:** built with PyO3 and maturin; Python can create tensors and build computation tapes.
- **PyTorch training:** supports character-level and BPE-based GPT training.
- **Rust inference:** includes a Rayon-backed full-sequence forward pass and a separate Metal-backed incremental path with a KV cache.
- **Web demo:** serves generated text through Flask, with Apple Silicon/MPS support in the default script.
- **Performance:** small- and educational-scale only. The Rust matmul and training core are not optimized for large models.

No pretrained model is guaranteed to produce coherent or factually accurate answers. The included checkpoints are artifacts for experimentation and the chat UI explicitly describes the model quality as limited.

## Features

### Rust tensor engine

- 2D row-major `Tensor` storage with `[rows, cols]` shapes
- matrix multiplication
- element-wise addition
- transpose, scale, sum, split, and column concatenation
- ReLU and softmax
- layer normalization
- row gathering for embedding lookup
- softmax cross-entropy
- reverse-mode gradient calculation through `TensorTape`
- per-node operator tracing and gradient inspection

### PyO3/Python API

The compiled module exposes:

- `vexel.Tensor`
- `vexel.TensorTape`
- `vexel.PyGptWeights` for incremental inference using exported JSON weights

Tensor operations are exchanged as nested Python lists through `Tensor.tolist()`. This is intentionally non-zero-copy and easy to inspect.
`PyGptWeights` is a separate inference interface: it accepts one token ID and position per call and requires an Apple Metal device.

### GPT implementations

The repository contains several related implementations:

| Implementation | Purpose |
|---|---|
| `python/gpt.py` | Character-level GPT with the Rust `TensorTape` used for autograd |
| `python/train_torch.py` | Readable PyTorch GPT class and character-level training loop |
| `python/train_v2.py` | Mixed-dataset PyTorch training |
| `python/train_bpe_gpt.py` | BPE-based training and checkpoint tracking |
| `src/inference.rs` | Rust full-sequence GPT forward pass using exported JSON weights |
| `src/fast_inference.rs` | Incremental Rust inference with a per-layer KV cache and Metal matmul |
| `python/web_server.py` | Flask inference demo for code completion |

All implementations use token embeddings, learned positional embeddings, pre-norm-style blocks, causal multi-head attention, a ReLU feed-forward network, final layer normalization, and a tied-independent LM head (no final head tie).

## Repository layout

```text
src/
  tensor.rs       2D tensor implementation
  ops.rs          forward tensor operations
  tensor_tape.rs  tape nodes and backward pass
  attention.rs    attention-related utilities
  inference.rs    Rust GPT forward inference
  fast_inference.rs Metal-backed incremental inference and KV cache
  python.rs       PyO3 class/module bindings
  main.rs         placeholder Rust binary

python/
  gpt.py              Rust-autograd character GPT
  train.py            Rust-autograd Shakespeare training
  train_torch.py      PyTorch GPT and character training
  train_v2.py         mixed-domain PyTorch training
  bpe.py              byte-pair encoder
  train_bpe.py        BPE corpus preparation
  train_bpe_gpt.py    BPE GPT training
  export_to_json.py   export checkpoint tensors for Rust inference
  web_server.py       Flask server
  web_server_fast.py  Flask demo using cached Rust inference
  chat.html           browser chat UI

tests/
  Rust unit and gradient-check tests

data/
  Training, validation, tokenized, and exported-weight data
```

## Requirements

### Rust

- Rust 1.70 or newer is recommended
- Cargo
- A working C/C++ build toolchain

### Python

- Python 3.9 or newer
- `maturin`
- PyTorch for training and the Flask demo
- Flask for `python/web_server.py`

For macOS Apple Silicon, PyTorch MPS support is available when running a supported macOS/PyTorch combination.

Example package installation:

```bash
python3 -m pip install --upgrade pip
python3 -m pip install maturin torch flask
```

PyTorch installation should be selected according to your platform and CUDA or MPS requirements. The standard `pip install torch` command is usually sufficient on macOS, but PyTorch's official platform instructions may be preferable for CUDA systems.

## Quick start

### 1. Clone and enter the repository

```bash
git clone https://github.com/hchunhei81-cyber/vexel.git
cd vexel
```

### 2. Run the Rust test suite

```bash
cargo test
```

Useful individual test targets include:

```bash
cargo test --test tensor_gradcheck
cargo test --test transformer
cargo test --test inference
```

The inference test loads `data/vexel_weights.json`, creates token IDs `[0, 1, 2, 3]`, and verifies that forward logits have shape `[4, 4000]`.

### 3. Build and install the Python extension

For an editable development build:

```bash
python3 -m maturin develop --release
```

If this command is not in `PATH`, invoke it as:

```bash
python3 -m maturin develop --release
```

To build a wheel instead:

```bash
python3 -m maturin build --release
```

Install the wheel with:

```bash
python3 -m pip install target/wheels/*.whl
```

The Python package is sourced from `python/`, and the native module name is `vexel.vexel`.

### 4. Try the Rust/Python tensor API

The package currently exposes 2D tensors and the tape API:

```python
import vexel

x = vexel.Tensor([[1.0, 2.0], [3.0, 4.0]])
y = vexel.Tensor([[5.0, 6.0], [7.0, 8.0]])

tape = vexel.TensorTape()
x_node = tape.leaf(x)
y_node = tape.leaf(y)
z_node = tape.add(x_node, y_node)

print(x.shape)
print(tape.data(z_node).tolist())

tape.backward(z_node)
print(tape.grad(x_node).tolist())
print(tape.grad(y_node).tolist())
```

Tensor constructors require a non-empty rectangular list. The current implementation supports two-dimensional tensors only.

## Rust/Python training

The Rust-backed character-level trainer works on `data/shakespeare.txt`.

Because the script uses paths relative to the current working directory, run it from `python/`:

```bash
cd python
python3 train.py
```

What it does:

1. loads and character-tokenizes Shakespeare text;
2. creates a character vocabulary;
3. splits the IDs into train and validation sets;
4. initializes a GPT-style parameter set;
5. builds each forward graph in a `TensorTape`;
6. computes softmax cross-entropy;
7. performs reverse-mode backpropagation;
8. updates parameters with AdamW;
9. periodically prints validation loss and generated text.

Default character GPT configuration:

| Setting | Default |
|---|---:|
| Sequence length | 64 |
| Model width | 128 |
| Layers | 4 |
| Attention heads | 4 |
| FFN multiplier | 4 |
| Training steps | 3000 |

This path depends on both maturin and the `vexel` Python extension:

```bash
python3 -m maturin develop --release
cd python
python3 train.py
```

## PyTorch training

### Character-level GPT

Run:

```bash
cd python
python3 train_torch.py
```

This script trains on `data/shakespeare.txt` with a character tokenizer and selects MPS on Apple Silicon when available, otherwise CPU.

### Mixed-domain GPT

Run:

```bash
cd python
python3 train_v2.py
```

The mixed dataset uses the following default weighted sources:

| Source | Weight |
|---|---:|
| code | 0.4 |
| distilled code SFT | 0.4 |
| TinyStories | 0.1 |
| knowledge SFT | 0.1 |

The script defaults to 4000 training steps and saves:

- `python/ckpt_v2_step1000.pt`
- `python/ckpt_v2_step2000.pt`
- `python/ckpt_v2_step3000.pt`
- `python/ckpt_v2_step4000.pt`
- `python/ckpt_v2_final.pt`

Due to relative paths, run the script from `python/`.

## BPE workflow

### 1. Train a BPE tokenizer

From the repository root:

```bash
cd python
python3 train_bpe.py
```

The script combines code, TinyStories, and knowledge text, uses the first 5 million characters as tokenizer training text, trains a 4000-token vocabulary, and writes `data/bpe.json`.

Run the script from `python/` because the file paths begin with `data/` and `../data/` in the surrounding project scripts.

### 2. Prepare BPE-tokenized text

The repository includes several preparation utilities:

```bash
cd python
python3 prepare_bpe_data.py
python3 prepare_bpe_data_fast.py
python3 prepare_code_all.py
python3 prepare_code_completion.py
python3 prepare_knowledge_sft.py
```

Many preparation scripts assume a particular corpus layout, so inspect and update input/output paths before using them with new data.

### 3. Train a BPE GPT

From `python/`:

```bash
python3 train_bpe_gpt.py
```

The BPE training script uses:

| Setting | Default |
|---|---:|
| Vocabulary | 4000 |
| Sequence length | 256 |
| Model width | 512 |
| Layers | 8 |
| Attention heads | 8 |
| Training steps | 6000 |
| Batch size | 8 |
| Gradient accumulation | 4 |

The script:

- mixes BPE-tokenized code, distilled code, knowledge, and TinyStories data;
- loads `../best_ckpt.pt` at startup;
- continues training from that checkpoint;
- saves periodic step checkpoints as `../ckpt_bpe_step*.pt`;
- tracks the lowest validation loss and updates `../best_ckpt.pt`;
- writes `../ckpt_bpe.pt` at the end.

To start from an existing checkpoint, preserve the loaded checkpoint and verify that its architecture matches the BPE configuration. Starting with incompatible dimensions or checkpoint keys will fail.

## Export weights for Rust

The Rust inference test expects `data/vexel_weights.json`.

From `python/`:

```bash
python3 export_to_json.py
```

The default export script loads `../best_ckpt.pt` on CPU and exports a 4000-vocabulary, 256-context, 512-width, 8-layer/8-head layout. Its explicit configuration is:

Verify these settings against the checkpoint before changing models:

```python
cfg = {
    "vocab_size": 4000,
    "seq_len": 256,
    "d_model": 512,
    "n_layers": 8,
    "n_heads": 8,
    "ffn_mult": 4,
    "eps": 1e-5,
}
```

The exported file is JSON containing:

- model configuration;
- token embeddings;
- positional embeddings;
- per-block attention and FFN weights;
- final layer-normalization parameters;
- LM head weights.

For a different checkpoint, update both the `torch.load()` path and the exported configuration. Rust inference depends on exact tensor names and dimensions.

Then test Rust inference:

```bash
cargo test --test inference
```

### Choose a Rust inference path

The repository has two Rust forward-pass interfaces with different trade-offs:

| Path | Interface | Hardware and behavior |
|---|---|---|
| Full-sequence | Rust `GptWeights::forward(&[token_ids])` | Computes logits for every input position; no KV cache. The implementation uses Rayon for CPU matrix multiplication. |
| Incremental | Python `vexel.PyGptWeights` backed by `FastGptWeights` | Computes logits for one token at a time and retains keys/values between calls. Its matmul uses Apple Metal and converts operands to `f32`; it requires a working Metal device. |

Both paths consume token IDs and exported JSON weights; neither performs BPE tokenization or text decoding. Keep the tokenizer and checkpoint vocabulary aligned. For the incremental interface, call `reset_cache()` before a new prompt. Feed the prompt tokens in order with positions starting at zero, then pass each generated token at the next position:

```python
import vexel

model = vexel.PyGptWeights("data/vexel_weights.json")
model.reset_cache()

prompt_token_ids = [0, 1, 2]  # Replace with IDs from the matching tokenizer.
logits = []
for position, token_id in enumerate(prompt_token_ids):
    logits = model.forward(token_id, position)

generated = []
for position in range(len(prompt_token_ids), min(len(prompt_token_ids) + 20, 256)):
    next_token_id = max(range(len(logits)), key=logits.__getitem__)
    generated.append(next_token_id)
    logits = model.forward(next_token_id, position)
```

The current Python binding allocates a 256-position KV cache. Keep the prompt plus generated continuation within those positions. `forward()` returns one vocabulary-sized logits vector; the example uses greedy selection only and does not include temperature, top-k, or top-p sampling.

The standard `web_server.py` is a PyTorch/MPS demo. `web_server_fast.py` uses the cached Rust binding and therefore needs a compatible exported weight file, the matching BPE tokenizer, and Apple Metal. These scripts are experiments rather than interchangeable production servers.

## Browser demo

The Flask demo is tuned for a BPE GPT and expects the following files:

- `../data/bpe.json`
- `../best_ckpt.pt`

Start it from `python/`:

```bash
cd python
python3 web_server.py
```

Then open:

```text
http://127.0.0.1:5000
```

The server:

- loads the BPE tokenizer;
- constructs a 4000-vocab GPT with width 512, 8 layers, 8 heads, and 256 context;
- loads the checkpoint onto MPS;
- wraps prompts in `### 代码` and `### 补全`;
- generates up to 150 tokens;
- trims the response at a Markdown-style separator.

The default demo requires macOS with PyTorch MPS. To run on CPU, update both model and checkpoint placement in `web_server.py`:

```python
device = "cpu"
model = GPT(cfg).to(device)
model.load_state_dict(torch.load("../best_ckpt.pt", map_location=device))
```

Avoid MPS mapping when running outside macOS. The demo's default endpoint is intentionally bound to `127.0.0.1` only.

### Cached Rust demo

For incremental Rust inference, first build the Python extension from the repository root, and make sure `data/bpe.json` and `data/vexel_weights.json` match the same vocabulary and model:

```bash
python3 -m maturin develop --release
cd python
python3 web_server_fast.py
```

Open `http://127.0.0.1:5000`. This variant requires Apple Metal, resets the KV cache for each request, prefills the prompt token-by-token, then greedily generates up to 120 additional tokens (subject to the 256-position context limit). It is a small local demo, not a production server.

## Checkpoints and data

Included files may be large and were likely generated as training artifacts:

- `best_ckpt.pt`
- `ckpt_bpe.pt`
- `ckpt_bpe_step1000.pt` through `ckpt_bpe_step5000.pt`
- `python/ckpt_v2_final.pt`
- `python/ckpt_v2_step*.pt`
- `data/vexel_weights.json`

Checkpoints are not API guarantees. Inspect or re-export a checkpoint after changing:

- vocabulary size;
- context length;
- model width;
- layer count;
- attention-head count;
- FFN multiplier;
- checkpoint key names.

Keep backup copies of checkpoints before training scripts overwrite them.

## Running tests

Run all Rust tests:

```bash
cargo test
```

Run a release build:

```bash
cargo build --release
```

Representative test targets:

- `attention`
- `gather`
- `gradcheck`
- `inference`
- `json_replay`
- `layernorm`
- `mlp_xor`
- `softmax_ce`
- `tensor_gradcheck`
- `transformer`

List test targets with:

```bash
ls tests
```

## Known limitations

- Tensor support is limited to `[rows, cols]` and does not include arbitrary views or broadcasting in every dimension.
- Matmul is a straightforward CPU implementation.
- The standard Rust full-sequence inference path has no KV cache. The separate Metal-backed `PyGptWeights` path supports incremental cached inference.
- The cached Metal path is Apple-platform-specific, uses `f32` matrix multiplication, and has a fixed 256-position cache in the Python binding.
- Rust inference does not implement BPE decoding or CLI generation.
- The Rust executable in `src/main.rs` is only a placeholder.
- Python generation does not expose arbitrary sampling parameters in every script.
- Several scripts use fixed relative paths and assume execution from `python/`.
- Some scripts hard-code MPS and may need device edits for CPU or CUDA environments.
- Checkpoint architectures must be matched manually.
- JSON weight export is verbose and not suitable for production distribution.
- Training scripts may overwrite checkpoints in place.
- Generated text may be incorrect, repetitive, unsafe, or factually misleading.

## Development notes

- The Rust library name is `vexel`.
- The crate exposes PyO3 classes from `src/python.rs`.
- Maturin maps the native extension into the `vexel` Python package.
- The 2D tensor API accepts nested lists only in the PyO3 constructor.
- Gradients are stored directly on each `TensorTape` node.
- Operator names can be inspected with `TensorTape.op_name(index)`.

Example:

```python
import vexel

tape = vexel.TensorTape()
print(len(tape))
node = tape.leaf(vexel.Tensor([[1.0, 2.0]]))
print(tape.op_name(node))
```

## Troubleshooting

### `ModuleNotFoundError: No module named 'vexel'`

Build and install the extension from the repository root:

```bash
python3 -m maturin develop --release
```

Activate the correct virtual environment before running scripts.

### `torch.load()` cannot find a checkpoint

Scripts commonly use paths such as `../best_ckpt.pt` or `../ckpt_bpe.pt`. Run those scripts from `python/`:

```bash
cd python
python3 train_bpe_gpt.py
```

### Shape or missing-key checkpoint errors

Compare the script's `GPTConfig` with the saved state dictionary. Verify:

```text
vocab
seq_len
d_model
n_layers
n_heads
ffn_mult
eps
```

Checkpoint state keys must match the model class used to load them.

### MPS/device errors

For CPU:

```python
device = "cpu"
model = model.to(device)
```

Also change `torch.load(..., map_location=device)` and every input tensor's device.

### Rust weight loading panics

Check:

- `data/vexel_weights.json` exists;
- the JSON config dimensions match the checkpoint;
- every weight key listed in `GptWeights::load()` is present;
- 1D vectors were exported in the expected `(d, 1)` representation.

## Contributing

Contributions are welcome in:

- tensor operator coverage;
- autograd gradient correctness;
- attention and transformer tests;
- Rust/PyTorch parity checks;
- device support;
- checkpoint tooling;
- clearer training and preparation scripts;
- documentation and examples.

Before submitting changes:

```bash
cargo test
cargo fmt --check
```

Keep behavior changes focused and add a Rust test for a new operator or gradient rule.

## License

This project is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for the full license text.
