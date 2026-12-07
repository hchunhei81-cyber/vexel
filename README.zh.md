# Vexel

Vexel 是一个使用 Rust 和 Python 实现的轻量级、从零构建语言模型学习项目。

项目包含：

- Rust 中的极简二维张量引擎与反向模式自动微分；
- 基于 PyO3 的 Python 原生扩展；
- 字符级 GPT 与 Rust 张量自动求导接口；
- 基于 PyTorch 的实用训练与文本生成实现；
- 字节对编码（BPE）、混合语料训练、权重导出和 Rust 推理；
- 基于 Flask 与 HTML 的代码补全 Web 演示。

本项目主要用于教学、实验和理解模型训练流程，不是面向生产环境的推理框架。张量形状、广播规则、参数布局和训练路径刻意保持简单且可检查。

## 语言

- [English README](README.md)
- [中文说明](README.zh.md)

## 项目状态

- **Rust 核心：** 已包含二维张量运算、自动微分和 Rust GPT 前向传播。
- **Python 绑定：** 使用 PyO3 和 maturin 构建。
- **PyTorch 训练：** 支持字符级和 BPE 两种 GPT 训练方式。
- **Rust 推理：** 可读取导出的 JSON 权重并执行 GPT 前向计算。
- **Web 演示：** 通过 Flask 提供代码补全界面，默认脚本支持 macOS MPS。
- **性能定位：** 只适合小规模教学实验，matmul 和训练核心尚未针对大规模模型优化。

仓库中的预训练或示例权重不保证生成连贯、准确或安全的内容。Web 界面也明确说明模型效果有限。

## 功能特性

### Rust 张量引擎

- 基于行优先连续内存的二维 `Tensor`
- `[rows, cols]` 二维形状
- 矩阵乘法
- 元素级加法
- 转置、缩放、求和
- 按列拆分和拼接
- ReLU 与 softmax
- LayerNorm
- Embedding 行查找
- softmax cross entropy
- 基于 `TensorTape` 的反向自动微分
- 算子节点记录与梯度检查

### PyO3/Python API

编译后的原生模块暴露：

- `vexel.Tensor`
- `vexel.TensorTape`
- `vexel.PyGptWeights`：使用导出的 JSON 权重进行增量推理

Python 与 Rust之间通过嵌套列表交换二维张量。当前实现刻意不做零拷贝，以保持清晰和便于调试。
`PyGptWeights` 是独立的推理接口，每次调用接收一个 token ID 和位置，并且需要 Apple Metal 设备。

### GPT 实现

仓库包含多个相关实现：

| 实现 | 用途 |
|---|---|
| `python/gpt.py` | 使用 Rust `TensorTape` 完成字符级 GPT 自动求导 |
| `python/train_torch.py` | 易读的 PyTorch GPT 与字符级训练循环 |
| `python/train_v2.py` | 混合领域 PyTorch 训练 |
| `python/train_bpe_gpt.py` | BPE 模型训练与 checkpoint 保存 |
| `src/inference.rs` | 从 JSON 权重执行 Rust 全序列 GPT 前向计算 |
| `src/fast_inference.rs` | 基于逐层 KV Cache 与 Metal 矩阵乘法的增量 Rust 推理 |
| `python/web_server.py` | Flask 代码补全演示 |

各实现均使用：

- token embedding；
- 可学习的位置 embedding；
- pre-norm 风格的 Transformer block；
- 因果多头注意力；
- ReLU FFN；
- 最终 LayerNorm；
- 独立的语言模型输出头。

## 仓库结构

```text
src/
  tensor.rs       二维张量实现
  ops.rs          张量前向运算
  tensor_tape.rs  计算节点与反向传播
  attention.rs    注意力相关工具
  inference.rs    Rust GPT 前向推理
  fast_inference.rs Metal 增量推理与 KV Cache
  python.rs       PyO3 类和模块绑定
  main.rs         占位 Rust 可执行程序

python/
  gpt.py              Rust 自动求导字符 GPT
  train.py            Rust 自动求导莎士比亚训练
  train_torch.py      PyTorch GPT 和字符训练
  train_v2.py         混合领域 PyTorch 训练
  bpe.py              字节对编码器
  train_bpe.py        BPE 语料准备
  train_bpe_gpt.py    BPE GPT 训练
  export_to_json.py   导出 Rust 推理所需 JSON 权重
  web_server.py       Flask 服务
  web_server_fast.py  使用缓存 Rust 推理的 Flask 演示
  chat.html           浏览器聊天界面

tests/
  Rust 测试、梯度检查和组件测试

data/
  训练、验证、分词和权重导出数据
```

## 环境要求

### Rust

- 推荐 Rust 1.70 或更高版本
- Cargo
- 可用的 C/C++ 编译工具链

### Python

- Python 3.9 或更高版本
- `maturin`
- 训练和 Web 演示需要 PyTorch
- Web 演示需要 Flask

在 macOS Apple Silicon 上，可在支持的 macOS 与 PyTorch 环境中使用 MPS 加速。

示例安装：

```bash
python3 -m pip install --upgrade pip
python3 -m pip install maturin torch flask
```

建议按操作系统和硬件需求选择 PyTorch 安装方式。macOS 通常可使用上面的标准命令，CUDA 用户可参考 PyTorch 官方平台说明。

## 快速开始

### 1. 克隆并进入仓库

```bash
git clone https://github.com/hchunhei81-cyber/vexel.git
cd vexel
```

### 2. 运行 Rust 测试

```bash
cargo test
```

常用的单项测试：

```bash
cargo test --test tensor_gradcheck
cargo test --test transformer
cargo test --test inference
```

推理测试会读取 `data/vexel_weights.json`，使用 token `[0, 1, 2, 3]`，并验证 logits 为 `[4, 4000]`。

### 3. 构建并安装 Python 扩展

开发期可使用 editable build：

```bash
python3 -m maturin develop --release
```

若没有激活虚拟环境，请先激活相应环境，再执行该命令。

构建 wheel：

```bash
python3 -m maturin build --release
```

安装 wheel：

```bash
python3 -m pip install target/wheels/*.whl
```

Python 源码位于 `python/`，原生模块名为 `vexel.vexel`。

### 4. 使用 Rust/Python 张量 API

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

张量构造器要求传入非空的二维矩形嵌套列表。当前实现只支持二维张量。

## Rust/Python 字符级训练

Rust 自动微分字符级训练器使用 `data/shakespeare.txt`。

脚本中的路径以当前工作目录为基准，因此应从 `python/` 运行：

```bash
cd python
python3 train.py
```

脚本流程：

1. 读取莎士比亚文本；
2. 按字符建立词表；
3. 将字符 ID 分成训练集和验证集；
4. 初始化 GPT 参数；
5. 在 `TensorTape` 中构建每次前向图；
6. 计算 softmax cross entropy；
7. 执行反向传播；
8. 使用 AdamW 更新参数；
9. 定期打印验证损失和生成文本。

字符 GPT 默认配置：

| 参数 | 默认值 |
|---|---:|
| 序列长度 | 64 |
| 模型宽度 | 128 |
| Transformer 层数 | 4 |
| 注意力头数 | 4 |
| FFN 倍数 | 4 |
| 训练步数 | 3000 |

执行该训练前需要先构建 Python 原生扩展：

```bash
python3 -m maturin develop --release
cd python
python3 train.py
```

## PyTorch 训练

### 字符级 GPT

运行：

```bash
cd python
python3 train_torch.py
```

该脚本使用 `data/shakespeare.txt` 和字符分词器。脚本会在 Apple Silicon 上优先选择 MPS，否则使用 CPU。

### 混合领域 GPT

运行：

```bash
cd python
python3 train_v2.py
```

混合语料默认权重：

| 来源 | 权重 |
|---|---:|
| code | 0.4 |
| distilled code SFT | 0.4 |
| TinyStories | 0.1 |
| knowledge SFT | 0.1 |

脚本默认训练 4000 步，并保存：

- `python/ckpt_v2_step1000.pt`
- `python/ckpt_v2_step2000.pt`
- `python/ckpt_v2_step3000.pt`
- `python/ckpt_v2_step4000.pt`
- `python/ckpt_v2_final.pt`

因为脚本使用相对路径，请从 `python/` 目录运行。

## BPE 工作流

### 1. 训练 BPE 分词器

从仓库根目录进入 Python 目录：

```bash
cd python
python3 train_bpe.py
```

脚本会混合代码、TinyStories 和知识文本，截取前 500 万字符作为训练语料，训练 4000 token 的词表，并写入 `data/bpe.json`。

请从 `python/` 运行；脚本和周边工具大量使用相对路径。

### 2. 准备 BPE 分词后的文本

仓库提供多个语料准备工具：

```bash
cd python
python3 prepare_bpe_data.py
python3 prepare_bpe_data_fast.py
python3 prepare_code_all.py
python3 prepare_code_completion.py
python3 prepare_knowledge_sft.py
```

多数准备脚本假定了特定语料布局。使用新数据前，应检查并修改输入、输出路径。

### 3. 训练 BPE GPT

在 `python/` 中运行：

```bash
python3 train_bpe_gpt.py
```

默认配置：

| 参数 | 默认值 |
|---|---:|
| 词表大小 | 4000 |
| 序列长度 | 256 |
| 模型宽度 | 512 |
| Transformer 层数 | 8 |
| 注意力头数 | 8 |
| 训练步数 | 6000 |
| batch size | 8 |
| gradient accumulation | 4 |

脚本行为：

- 混合 BPE 化的代码、蒸馏代码、知识和 TinyStories 数据；
- 启动时读取 `../best_ckpt.pt`；
- 从该 checkpoint 继续训练；
- 定期保存 `../ckpt_bpe_step*.pt`；
- 跟踪最低验证损失并更新 `../best_ckpt.pt`；
- 结束时保存 `../ckpt_bpe.pt`。

若从已有 checkpoint 继续训练，必须确保词表、上下文长度和模型结构完全兼容。维度或键名不匹配会导致加载失败。

## 为 Rust 导出权重

Rust 推理测试读取 `data/vexel_weights.json`。

在 `python/` 中运行：

```bash
python3 export_to_json.py
```

默认脚本会在 CPU 上读取 `../best_ckpt.pt`，并导出词表 4000、上下文 256、宽度 512、8 层、8 头的结构。更换模型前应核对 checkpoint 的实际配置：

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

更换 checkpoint 前，应核对脚本中的模型架构和状态字典键。

导出文件包含：

- 模型配置；
- token embedding；
- positional embedding；
- 每个 block 的 attention 和 FFN 权重；
- 最终 LayerNorm 参数；
- LM head 权重。

测试 Rust 推理：

```bash
cargo test --test inference
```

### 选择 Rust 推理路径

仓库提供两种取舍不同的 Rust 前向计算接口：

| 路径 | 接口 | 硬件与行为 |
|---|---|---|
| 全序列 | Rust `GptWeights::forward(&[token_ids])` | 为输入序列中的每个位置计算 logits；不使用 KV Cache。矩阵乘法通过 Rayon 在 CPU 上执行。 |
| 增量式 | 由 `FastGptWeights` 实现的 Python `vexel.PyGptWeights` | 每次只计算一个 token 的 logits，并在调用间保留 key/value。矩阵乘法使用 Apple Metal，并将操作数转换为 `f32`；需要可用的 Metal 设备。 |

两种路径都接收 token ID 和导出的 JSON 权重；都不负责 BPE 分词或文本解码。请确保分词器与 checkpoint 使用相同词表。增量接口开始新提示前应调用 `reset_cache()`。依序传入提示 token，位置从 0 开始；之后在下一个位置传入每个新生成的 token：

```python
import vexel

model = vexel.PyGptWeights("data/vexel_weights.json")
model.reset_cache()

prompt_token_ids = [0, 1, 2]  # 请替换为匹配分词器编码得到的 ID。
logits = []
for position, token_id in enumerate(prompt_token_ids):
    logits = model.forward(token_id, position)

generated = []
for position in range(len(prompt_token_ids), min(len(prompt_token_ids) + 20, 256)):
    next_token_id = max(range(len(logits)), key=logits.__getitem__)
    generated.append(next_token_id)
    logits = model.forward(next_token_id, position)
```

当前 Python 绑定分配了长度为 256 的 KV Cache。提示和生成内容总长度必须保持在该范围内。`forward()` 返回长度为词表大小的 logits 向量；示例仅展示贪心选择，不包含 temperature、top-k 或 top-p 采样。

标准 `web_server.py` 是 PyTorch/MPS 演示；`web_server_fast.py` 使用带缓存的 Rust 绑定，因此需要兼容的导出权重、匹配的 BPE 分词器及 Apple Metal。这些脚本是实验用途，并非可互换的生产服务器。

## 浏览器演示

Flask 演示面向 BPE GPT，并预期以下文件：

- `../data/bpe.json`
- `../best_ckpt.pt`

从 `python/` 启动：

```bash
cd python
python3 web_server.py
```

浏览器打开：

```text
http://127.0.0.1:5000
```

服务会：

- 加载 BPE 分词器；
- 构建词表 4000、宽度 512、8 层、8 头、上下文 256 的 GPT；
- 将 checkpoint 加载到 MPS；
- 将提示包装为 `### 代码` 和 `### 补全`；
- 最多生成 150 个 token；
- 在 Markdown 分隔符处截断响应。

默认演示要求 macOS 和 PyTorch MPS。若在 CPU 上运行，应修改 `web_server.py`：

```python
device = "cpu"
model = GPT(cfg).to(device)
model.load_state_dict(torch.load("../best_ckpt.pt", map_location=device))
```

非 macOS 环境不要使用 MPS 映射。演示服务只绑定到 `127.0.0.1`。

### 带缓存的 Rust 演示

若要使用增量 Rust 推理，先在仓库根目录构建 Python 扩展，并确认 `data/bpe.json` 与 `data/vexel_weights.json` 使用相同词表和模型配置：

```bash
python3 -m maturin develop --release
cd python
python3 web_server_fast.py
```

浏览器打开 `http://127.0.0.1:5000`。此版本需要 Apple Metal；每次请求都会重置 KV Cache，逐 token 处理提示，然后使用贪心策略最多生成 120 个 token（仍受 256 位置上下文限制）。这是本地小型演示，并非生产服务器。

## Checkpoint 与数据

仓库中可能包含较大的训练产物：

- `best_ckpt.pt`
- `ckpt_bpe.pt`
- `ckpt_bpe_step1000.pt` 至 `ckpt_bpe_step5000.pt`
- `python/ckpt_v2_final.pt`
- `python/ckpt_v2_step*.pt`
- `data/vexel_weights.json`

checkpoint 不保证具备长期兼容性。更改以下配置后，应重新导出或重新训练：

- 词表大小；
- 上下文长度；
- 模型宽度；
- 层数；
- attention head 数；
- FFN 倍数；
- checkpoint 键名。

训练脚本可能覆盖现有 checkpoint，建议先保存备份。

## 运行测试

运行全部 Rust 测试：

```bash
cargo test
```

构建 release 版本：

```bash
cargo build --release
```

主要测试目标包括：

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

列出测试文件：

```bash
ls tests
```

## 已知限制

- 张量只支持 `[rows, cols]`，不支持任意维度 view 和全面广播。
- 常规 Rust 张量 matmul 是朴素 CPU 实现。
- 标准 Rust 全序列推理路径没有 KV Cache；另有基于 Metal 的 `PyGptWeights` 路径支持增量缓存推理。
- 带缓存的 Metal 路径仅适用于 Apple 平台，矩阵乘法使用 `f32`，Python 绑定中的缓存长度固定为 256。
- Rust 推理尚未实现 BPE 解码和命令行生成。
- `src/main.rs` 中的可执行入口只是占位程序。
- 多个 Python 生成脚本没有统一暴露采样参数。
- 部分脚本使用固定相对路径，假定在 `python/` 中运行。
- 部分脚本硬编码 MPS，需要为 CPU 或 CUDA 环境手动修改。
- checkpoint 架构必须手动匹配。
- JSON 权重导出冗长，不适合生产分发。
- 训练脚本可能原地覆盖 checkpoint。
- 生成文本可能重复、错误、不安全或包含误导信息。

## 开发说明

- Rust 库名为 `vexel`。
- PyO3 类绑定位于 `src/python.rs`。
- maturin 将原生扩展映射到 `vexel` Python 包。
- PyO3 构造器只接受嵌套列表二维张量。
- 梯度保存在 `TensorTape` 的节点中。
- 可通过 `TensorTape.op_name(index)` 查看算子名称。

示例：

```python
import vexel

tape = vexel.TensorTape()
print(len(tape))
node = tape.leaf(vexel.Tensor([[1.0, 2.0]]))
print(tape.op_name(node))
```

## 常见问题

### `ModuleNotFoundError: No module named 'vexel'`

在仓库根目录构建并安装原生扩展：

```bash
python3 -m maturin develop --release
```

运行脚本前请确认已激活正确的虚拟环境。

### `torch.load()` 找不到 checkpoint

脚本可能使用 `../best_ckpt.pt` 或 `../ckpt_bpe.pt` 等相对路径，请从 `python/`运行：

```bash
cd python
python3 train_bpe_gpt.py
```

### checkpoint shape 或 missing-key 错误

对比脚本中的 `GPTConfig` 与已保存的 state dictionary，确认：

```text
vocab
seq_len
d_model
n_layers
n_heads
ffn_mult
eps
```

状态字典键必须与加载它的模型类匹配。

### MPS 或设备错误

在 CPU 上运行时：

```python
device = "cpu"
model = model.to(device)
```

同时修改 `torch.load(..., map_location=device)`，并确保所有输入张量位于相同设备。

### Rust 权重加载异常或 panic

检查：

- `data/vexel_weights.json` 是否存在；
- JSON 配置维度是否与 checkpoint 一致；
- `GptWeights::load()` 所需的权重键是否全部存在；
- 一维向量是否按预期导出为 `(d, 1)`。

## 贡献

欢迎参与以下方向：

- 增加张量运算；
- 校验自动微分梯度；
- 补充 attention 和 Transformer 测试；
- 验证 Rust 与 PyTorch 数值一致性；
- 增加设备支持；
- 改进 checkpoint 工具；
- 优化训练和语料准备脚本；
- 补充文档和示例。

提交改动前运行：

```bash
cargo test
cargo fmt --check
```

保持改动聚焦，并为新增算子或梯度规则添加 Rust 测试。

## 许可证

本项目采用 Apache License 2.0 许可证。完整条款请参阅 [LICENSE](LICENSE)。
