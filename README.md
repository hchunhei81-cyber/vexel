============================================================
VEXEL — 从零手写 Transformer 引擎
============================================================

一个从标量自动微分开始，逐步构建到完整 GPT 的 Rust + Python 项目。
不依赖 HuggingFace，不调用 nn.Transformer，每一行 autograd 都是手写的。

------------------------------------------------------------
目录结构
------------------------------------------------------------

vexel/
├── Cargo.toml                  Rust crate 配置
├── build.rs                    PyO3 链接配置（macOS）
├── pyproject.toml              maturin 配置
├── src/
│   ├── lib.rs                  标量 Tape + 模块入口
│   ├── tensor.rs               2D Tensor：matmul/transpose/broadcast/gather
│   ├── ops.rs                  算子前向+反向：softmax/softmax_ce/layernorm/relu 等
│   ├── tensor_tape.rs          张量级 autograd（枚举式 tape）
│   ├── attention.rs            单头/多头 causal attention + Transformer block
│   └── python.rs               PyO3 绑定：Tensor + TensorTape
├── tests/
│   ├── gradcheck.rs            标量 autograd 梯度检查
│   ├── tensor_gradcheck.rs     matmul 有限差分
│   ├── json_replay.rs          numpy golden 对拍
│   ├── softmax_ce.rs           softmax_ce 前向/反向/数值稳定
│   ├── layernorm.rs            LayerNorm 前向/反向
│   ├── gather.rs               gather_rows 前向/scatter_add 反向
│   ├── attention.rs            单头 causal attention 前向/反向
│   ├── transformer.rs          Transformer block shape + 有限差分
│   └── mlp_xor.rs              2 层 MLP 过拟合 XOR
├── python/
│   ├── vexel/                  Python 包（maturin 生成 .so）
│   ├── tokenizer.py            字符级 tokenizer
│   ├── data.py                 数据管道
│   ├── data_mix.py             多领域数据混合
│   ├── gpt.py                  手写 GPT 骨架（forward + generate）
│   ├── optim.py                AdamW
│   ├── train.py                Rust 引擎 XOR/冒烟训练
│   ├── train_torch.py          PyTorch 对照线（MPS）
│   ├── train_v2.py             阶段 1：25M 多领域 GPT
│   ├── smoke_train.py          固定 target 收敛验证
│   └── attention_demo.py       单头 attention numpy 对拍
└── data/
    ├── shakespeare.txt         tiny shakespeare（1.1M chars）
    ├── zh_prose.txt            中文占位（阶段 1）
    └── code.txt                本地代码片段

------------------------------------------------------------
环境准备
------------------------------------------------------------

# 1. Rust + maturin
cargo --version          # 需要 1.60+
pip install maturin

# 2. Python 3.12 环境（PyO3 0.22 不支持 3.14）
conda create -n vexel python=3.12 -y
conda activate vexel
pip install numpy torch

# 3. 构建 Python 扩展
cd /Users/otis/vexel
maturin develop --release

# 4. 验证
python -c "import vexel; print(vexel.TensorTape)"
cargo test

------------------------------------------------------------
Rust 引擎
------------------------------------------------------------

# 全量测试（约 20 个）
cargo test

# 单个模块
cargo test attention -- --nocapture
cargo test layernorm -- --nocapture

# 有限差分梯度检查
cargo test *_finite_diff -- --nocapture

引擎核心：
- src/lib.rs       标量 Tape（f64 节点 + 枚举 op）
- src/tensor_tape.rs  张量 Tape（Tensor 节点 + 枚举 op）
- 所有算子：前向 + 反向 + 有限差分验证
- 支持：matmul / add(broadcast) / tanh / relu / softmax /
        softmax_ce / transpose / scale / sum / layernorm /
        split_cols / concat_cols / gather_rows

------------------------------------------------------------
Python 对照线
------------------------------------------------------------

# PyTorch MPS 对照（同配置，验证 Rust 数值正确）
cd python
python train_torch.py

# 阶段 1：25M 参数多领域 GPT
python train_v2.py

# 固定 target 冒烟（验证训练管线）
python smoke_train.py

PyTorch 线用 nn.Module 实现，配置和 Rust 线完全一致，
用于快速验证 loss 趋势和生成质量。

------------------------------------------------------------
已完成的里程碑
------------------------------------------------------------

Day 1  标量 autograd（2 测试）
Day 2  Tensor + matmul 前/反向（3 测试）
Day 3  softmax_ce + broadcast add + MLP XOR（5 测试）
Day 4  PyO3 桥接 + Python XOR 收敛（1 测试）
Day 5  transpose/scale/softmax/sum + causal attention（2 测试）
Day 6  LayerNorm + ReLU + split/concat + 多头 + Transformer block（4 测试）
Day 7  gather_rows + 完整 GPT forward + AdamW（3 测试）
       固定 target 收敛到 0.0037，管线验证通过
Day 8  PyTorch MPS 对照线 + 阶段 1 多领域训练
       batch=16：val 1.78 → 阶段 1 val 0.70（中文重复，失真）
       调整权重后重训：预期 val 1.0-1.2（真实能力）

------------------------------------------------------------
关键设计决策
------------------------------------------------------------

1. Tape 设计：枚举式 op，不用 Box<dyn Fn>
   理由：Rust 借用规则下 dyn Fn 难管理，枚举更透明

2. 每步新建 Tape
   理由：避免节点无限累积，教学版最清晰的生命周期

3. 2D Tensor，不做 N 维
   理由：attention 用 split/concat 循环处理多头，
         Day 6 验证可行，N 维等真正需要时再上

4. batch 放 Python 循环，Rust 侧单序列
   理由：PyO3 传 Vec<BlockParams> 麻烦，
         Python 编排更灵活

5. AdamW 放 Python
   理由：优化器逻辑简单、改得勤、性能不是瓶颈

6. PyO3 暴露最小 API
   理由：Tensor + TensorTape 两个类，
         Python 侧完全控制编排

------------------------------------------------------------
已知限制
------------------------------------------------------------

- 字符级 tokenizer：中文 vocab 大，信息密度低
- batch_size=1 时梯度噪声大（Rust 线）
- 中文数据是占位（《道德经》重复），真实中文需要几 MB 语料
- 代码数据仅 21K token，模型学不到代码能力
- 25M 参数模型无法覆盖物理/化学等专业领域
  需要 1B+ 参数 + 对应领域数据

------------------------------------------------------------
阶段 2+ 规划
------------------------------------------------------------

阶段 2  手写 BPE tokenizer（vocab 8000-32000）
        需要：下载真实多领域数据（tiny stories / 中文维基 / The Stack 子集）

阶段 3  SFT（指令微调）
        数据：Alpaca 52K / GSM8K / CodeAlpaca
        目标：按指令回答、写简单函数、两步推理

阶段 4  可验证奖励的 RL
        数学：答案匹配 reward，GRPO/PPO
        代码：单元测试通过率 reward
        这是能力跃迁的关键

阶段 5  推理时增强
        CoT / self-consistency / best-of-N / 工具调用

------------------------------------------------------------
参考
------------------------------------------------------------

- Karpathy: micrograd, minGPT, nanoGPT
- PyO3 文档: https://pyo3.rs
- Maturin: https://maturin.rs
- LayerNorm 反向推导: https://arxiv.org/abs/1607.06450
- Attention: https://arxiv.org/abs/1706.03762

------------------------------------------------------------
Vexel — 每一行都手写，每一个梯度都验证过。
------------------------------------------------------------