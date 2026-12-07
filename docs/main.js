const state = {
  lang: "en",
  theme: "light",
};

const translations = {
  en: {
    "page-title": "Vexel - From-scratch language model lab",
    "page-description": "Explore Vexel, a compact Rust and Python language-model learning project.",
    disclaimer: "Experimental model lab - outputs may be incoherent or factually inaccurate.",
    kicker: "Language model systems lab",
    "hero-title-first": "Build less.",
    "hero-title-second": "Understand more.",
    "hero-desc":
      "Vexel is a compact language-model project for learning tensor math, reverse-mode autograd, GPT architecture, training, export, and Rust inference end to end.",
    "cta-start": "Start building",
    "cta-source": "View source",
    "from-scratch": "From scratch",
    "metric-paths": "Rust inference paths",
    "metric-tensors": "tensors",
    "metric-tape": "tape",
    "metric-rust": "tensor core",
    "metric-python": "Python bridge",
    "metric-bpe": "subword data",
    "metric-json": "weight export",
    "nav-overview": "Overview",
    "nav-workflow": "Workflow",
    "nav-features": "Features",
    "nav-architecture": "Architecture",
    "nav-quickstart": "Quick start",
    "overview-kicker": "01 / overview",
    "overview-title": "Three runtimes. One learning path.",
    "overview-desc": "Compare the implementation surfaces and follow one concept without hiding the mechanics behind a framework.",
    "table-surface": "Surface",
    "table-role": "Role",
    "table-implementation": "Implementation",
    "table-best": "Best for",
    "table-rust": "Rust core",
    "table-rust-role": "Tensor and autograd engine",
    "table-rust-impl": "2D row-major storage, tape nodes, operators",
    "table-rust-best": "Understanding layout and gradients",
    "table-python": "Python API",
    "table-python-role": "Interactive experiment layer",
    "table-python-impl": "PyO3 bindings for Tensor, TensorTape, and cached GPT inference",
    "table-python-best": "Fast debugging and small demos",
    "table-torch-role": "Practical training",
    "table-torch-impl": "Character and BPE GPT loops",
    "table-torch-best": "Datasets, checkpoints, generation",
    "table-inference": "Rust inference",
    "table-inference-role": "Full-sequence and cached forward paths",
    "table-inference-impl": "Rayon CPU inference plus an Apple Metal incremental path",
    "table-inference-best": "Inspecting deployment mechanics",
    "workflow-kicker": "02 / workflow",
    "workflow-title": "From text to generated tokens",
    "workflow-desc": "Follow data preparation, tokenization, training, and export, then choose an inference path that fits your hardware.",
    "flow-prepare": "prepare",
    "flow-corpus": "Corpus",
    "flow-corpus-desc": "Select character text or prepare mixed code, story, and knowledge datasets.",
    "flow-encode": "encode",
    "flow-tokenizer": "Tokenizer",
    "flow-tokenizer-desc": "Use character IDs or train a byte-pair tokenizer that must match the model vocabulary.",
    "flow-train": "train",
    "flow-gpt-desc": "Train a causal Transformer with attention, normalization, a ReLU MLP, and checkpointed weights.",
    "flow-export": "export",
    "flow-inference": "Inference",
    "flow-inference-desc": "Export model tensors to JSON, then run full-sequence or cached Rust inference.",
    "runtime-options-label": "Inference runtime options",
    "runtime-cpu-tag": "RUST / FULL SEQUENCE",
    "runtime-cpu-title": "Start with the complete context",
    "runtime-cpu-desc": "GptWeights::forward accepts token IDs and returns logits for every position. It is the simpler path for inspecting a whole forward pass, without a KV cache.",
    "runtime-metal-tag": "RUST / INCREMENTAL",
    "runtime-metal-title": "Reuse attention keys and values",
    "runtime-metal-desc": "PyGptWeights.forward(token, pos) advances one token at a time. The Python binding has a 256-position cache; this path uses Apple Metal and requires a Metal-capable device.",
    "runtime-python-tag": "PYTORCH / DEMO",
    "runtime-python-title": "Run the browser example",
    "runtime-python-desc": "web_server.py uses the PyTorch model and MPS where configured. Tokenization and text decoding remain in Python in both demos.",
    "features-kicker": "03 / features",
    "features-title": "Mechanisms you can inspect",
    "features-desc": "Search the implemented systems and jump into the code that owns them.",
    "search-placeholder": "Search capabilities...",
    "search-label": "Search capabilities",
    "feature-tensor-title": "2D Tensor Engine",
    "feature-tensor-desc": "Row-major storage with matmul, transpose, scale, sum, split, concat, ReLU, and softmax.",
    "feature-autograd-title": "Reverse Autograd",
    "feature-autograd-desc": "Tape-based gradient tracing makes every recorded operator and gradient inspectable.",
    "feature-gpt-title": "GPT Forward Pass",
    "feature-gpt-desc": "Causal attention, embeddings, pre-norm blocks, ReLU MLP, and final LM logits.",
    "feature-python-title": "Python Bridge",
    "feature-python-desc": "PyO3 exposes Tensor, TensorTape, and cached GPT inference through a compact Python API.",
    "feature-bpe-title": "BPE Training",
    "feature-bpe-desc": "Corpus preparation, subword vocabulary, mixed-domain data, and checkpoint tracking.",
    "feature-export-title": "Export and Chat",
    "feature-export-desc": "JSON weight export, Rust forward inference, and a limited Flask completion demo.",
    "feature-cache-title": "Cached Rust Inference",
    "feature-cache-desc": "A Metal-backed incremental path reuses per-layer key/value state and returns logits for the newest token.",
    "feature-tag-rust": "RUST CORE",
    "feature-tag-tape": "TENSOR TAPE",
    "feature-tag-architecture": "ARCHITECTURE",
    "feature-tag-python": "MATURE / PYO3",
    "feature-tag-pytorch": "PYTORCH",
    "feature-tag-demo": "DEMO",
    "feature-tag-metal": "METAL / KV CACHE",
    "architecture-kicker": "04 / architecture",
    "architecture-title": "Trace the system",
    "architecture-desc": "Select a layer to inspect its role and owned components.",
    "arch-tensor-label": "01 / foundation",
    "arch-tensor-title": "Tensor + Tape",
    "arch-attention-label": "02 / model core",
    "arch-attention-title": "Attention + GPT",
    "arch-python-label": "03 / interface",
    "arch-python-title": "PyO3 + Training",
    "arch-inference-label": "04 / deployment",
    "arch-inference-title": "Export + Cached Inference",
    "quickstart-kicker": "05 / quick start",
    "quickstart-title": "Run the learning loop.",
    "quickstart-desc": "Build the native module, run the tests, and then open the smallest pieces of the implementation.",
    copy: "Copy",
    "status-kicker": "06 / status",
    "status-title": "What is working now",
    "status-core-title": "Tensor operations and autograd",
    "status-core-desc": "Usable 2D storage, operators, tape nodes, and gradient checks.",
    "status-training-title": "Character and BPE GPT",
    "status-training-desc": "PyTorch training paths for character and mixed-domain corpora.",
    "status-quality-title": "Production readiness",
    "status-quality-desc": "Educational-scale only; not optimized for large models or factual reliability.",
    available: "available",
    "not-planned": "not planned",
    "status-core-label": "CORE",
    "status-training-label": "TRAINING",
    "status-quality-label": "QUALITY",
    "footer-tagline": "/ from-scratch learning systems",
    "footer-readme": "README",
    "footer-top": "Top",
    copied: "Copied to clipboard",
    "copy-unavailable": "Copy unavailable",
    "module-count": (count) => `${count} module${count === 1 ? "" : "s"}`,
    "theme-light": "Light",
    "theme-dark": "Dark",
    "theme-to-light": "Switch to light mode",
    "theme-to-dark": "Switch to dark mode",
    "lang-to-zh": "Switch to Chinese",
    "lang-to-en": "Switch to English",
    "mobile-menu-label": "Open navigation",
    "main-navigation": "Main navigation",
    "terminal-example-label": "Tensor autograd example",
    "metrics-label": "Project metrics",
  },
  zh: {
    "page-title": "Vexel - 从零构建语言模型",
    "page-description": "了解 Vexel：一个精简的 Rust 与 Python 语言模型学习项目。",
    disclaimer: "实验型模型项目 - 输出可能不连贯或存在事实错误。",
    kicker: "语言模型系统实验室",
    "hero-title-first": "少写一些。",
    "hero-title-second": "多理解一些。",
    "hero-desc":
      "Vexel 是一个精简的语言模型项目，用于学习张量运算、反向自动微分、GPT 架构、训练、权重导出与 Rust 推理。",
    "cta-start": "开始探索",
    "cta-source": "查看源码",
    "from-scratch": "从零构建",
    "metric-paths": "种 Rust 推理路径",
    "metric-tensors": "张量",
    "metric-tape": "计算带",
    "metric-rust": "张量核心",
    "metric-python": "Python 接口",
    "metric-bpe": "子词数据",
    "metric-json": "权重导出",
    "nav-overview": "项目概览",
    "nav-workflow": "工作流程",
    "nav-features": "功能",
    "nav-architecture": "架构",
    "nav-quickstart": "快速开始",
    "overview-kicker": "01 / 项目概览",
    "overview-title": "三种运行环境，一条学习路径。",
    "overview-desc": "对比不同实现，循着一个概念深入理解，不把底层机制藏在框架之后。",
    "table-surface": "部分",
    "table-role": "职责",
    "table-implementation": "实现方式",
    "table-best": "适合用途",
    "table-rust": "Rust 核心",
    "table-rust-role": "张量与自动微分引擎",
    "table-rust-impl": "二维行优先存储、计算带节点与算子",
    "table-rust-best": "理解内存布局与梯度",
    "table-python": "Python API",
    "table-python-role": "交互式实验层",
    "table-python-impl": "通过 PyO3 绑定 Tensor、TensorTape 与缓存式 GPT 推理",
    "table-python-best": "快速调试与小型演示",
    "table-torch-role": "实用训练",
    "table-torch-impl": "字符级与 BPE GPT 训练流程",
    "table-torch-best": "数据集、检查点与文本生成",
    "table-inference": "Rust 推理",
    "table-inference-role": "全序列与缓存式前向计算",
    "table-inference-impl": "Rayon CPU 推理与 Apple Metal 增量推理",
    "table-inference-best": "理解部署机制",
    "workflow-kicker": "02 / 工作流程",
    "workflow-title": "从文本到生成的 token",
    "workflow-desc": "从数据准备、分词、训练与权重导出开始，再按硬件选择合适的推理路径。",
    "flow-prepare": "准备",
    "flow-corpus": "语料",
    "flow-corpus-desc": "选择字符语料，或准备代码、故事与知识等混合数据。",
    "flow-encode": "编码",
    "flow-tokenizer": "分词器",
    "flow-tokenizer-desc": "使用字符 ID，或训练需与模型词表匹配的字节对分词器。",
    "flow-train": "训练",
    "flow-gpt-desc": "训练因果 Transformer：包括注意力、归一化、ReLU MLP 与 checkpoint 保存。",
    "flow-export": "导出",
    "flow-inference": "推理",
    "flow-inference-desc": "将模型权重导出为 JSON，再运行全序列或缓存式 Rust 推理。",
    "runtime-options-label": "推理运行路径选项",
    "runtime-cpu-tag": "RUST / 全序列",
    "runtime-cpu-title": "从完整上下文开始",
    "runtime-cpu-desc": "GptWeights::forward 接收 token ID 并返回每个位置的 logits。该路径更适合观察完整前向计算，不使用 KV Cache。",
    "runtime-metal-tag": "RUST / 增量式",
    "runtime-metal-title": "复用注意力键和值",
    "runtime-metal-desc": "PyGptWeights.forward(token, pos) 每次处理一个 token。Python 绑定使用长度 256 的缓存；该路径基于 Apple Metal，需要支持 Metal 的设备。",
    "runtime-python-tag": "PYTORCH / 演示",
    "runtime-python-title": "运行浏览器示例",
    "runtime-python-desc": "web_server.py 使用 PyTorch 模型，并在配置时选择 MPS。两个演示中的分词与文本解码仍由 Python 处理。",
    "features-kicker": "03 / 功能",
    "features-title": "可检查的系统机制",
    "features-desc": "搜索已实现的模块，并查看对应代码。",
    "search-placeholder": "搜索功能...",
    "search-label": "搜索功能",
    "feature-tensor-title": "二维张量引擎",
    "feature-tensor-desc": "行优先存储，支持矩阵乘法、转置、缩放、求和、拆分、拼接、ReLU 和 Softmax。",
    "feature-autograd-title": "反向自动微分",
    "feature-autograd-desc": "通过计算带跟踪梯度，可检查每个记录的算子与梯度。",
    "feature-gpt-title": "GPT 前向计算",
    "feature-gpt-desc": "因果注意力、嵌入、Pre-Norm 模块、ReLU MLP 与最终语言模型 logits。",
    "feature-python-title": "Python 接口",
    "feature-python-desc": "PyO3 通过精简 Python API 暴露 Tensor、TensorTape 与缓存式 GPT 推理。",
    "feature-bpe-title": "BPE 训练",
    "feature-bpe-desc": "语料准备、子词词表、混合领域数据与检查点跟踪。",
    "feature-export-title": "权重导出与聊天",
    "feature-export-desc": "JSON 权重导出、Rust 前向推理，以及功能有限的 Flask 补全演示。",
    "feature-cache-title": "带缓存的 Rust 推理",
    "feature-cache-desc": "基于 Metal 的增量路径复用每层 key/value 状态，只返回最新 token 的 logits。",
    "feature-tag-rust": "RUST 核心",
    "feature-tag-tape": "张量计算带",
    "feature-tag-architecture": "系统架构",
    "feature-tag-python": "PYO3 接口",
    "feature-tag-pytorch": "PYTORCH",
    "feature-tag-demo": "演示",
    "feature-tag-metal": "METAL / KV CACHE",
    "architecture-kicker": "04 / 系统架构",
    "architecture-title": "追踪系统组成",
    "architecture-desc": "选择一个层级，查看它的职责与组件。",
    "arch-tensor-label": "01 / 基础层",
    "arch-tensor-title": "Tensor + 计算带",
    "arch-attention-label": "02 / 模型核心",
    "arch-attention-title": "注意力 + GPT",
    "arch-python-label": "03 / 接口层",
    "arch-python-title": "PyO3 + 训练",
    "arch-inference-label": "04 / 部署层",
    "arch-inference-title": "权重导出与缓存推理",
    "quickstart-kicker": "05 / 快速开始",
    "quickstart-title": "运行学习流程。",
    "quickstart-desc": "构建原生模块、运行测试，再从最小的实现单元开始阅读。",
    copy: "复制",
    "status-kicker": "06 / 项目状态",
    "status-title": "目前已实现的功能",
    "status-core-title": "张量运算与自动微分",
    "status-core-desc": "可用的二维存储、算子、计算带节点与梯度检查。",
    "status-training-title": "字符级与 BPE GPT",
    "status-training-desc": "支持字符级和混合领域语料的 PyTorch 训练流程。",
    "status-quality-title": "生产环境就绪度",
    "status-quality-desc": "仅适用于教育与实验，未针对大型模型或事实可靠性进行优化。",
    available: "可用",
    "not-planned": "暂未计划",
    "status-core-label": "核心",
    "status-training-label": "训练",
    "status-quality-label": "可靠性",
    "footer-tagline": "/ 从零构建的学习系统",
    "footer-readme": "项目说明",
    "footer-top": "回到顶部",
    copied: "已复制到剪贴板",
    "copy-unavailable": "无法复制",
    "module-count": (count) => `${count} 个模块`,
    "theme-light": "浅色",
    "theme-dark": "深色",
    "theme-to-light": "切换到浅色模式",
    "theme-to-dark": "切换到深色模式",
    "lang-to-zh": "切换到中文",
    "lang-to-en": "切换到英文",
    "mobile-menu-label": "打开导航菜单",
    "main-navigation": "主导航",
    "terminal-example-label": "张量自动微分示例",
    "metrics-label": "项目指标",
  },
};

const archData = {
  tensor: {
    en: {
      index: "01 / FOUNDATION",
      title: "Tensor + Tape",
      description: "The Rust core stores two-dimensional matrices in row-major order and records operators into a reverse-mode computation tape.",
      chips: ["Tensor", "TensorTape", "Matmul", "Softmax", "Backward"],
      note: "src/tensor.rs / src/tensor_tape.rs",
    },
    zh: {
      index: "01 / 基础层",
      title: "Tensor + Tape",
      description: "Rust 核心使用行优先顺序存储二维矩阵，并将算子记录到反向自动微分计算带中。",
      chips: ["张量", "计算带", "矩阵乘法", "Softmax", "反向传播"],
      note: "src/tensor.rs / src/tensor_tape.rs",
    },
  },
  attention: {
    en: {
      index: "02 / MODEL CORE",
      title: "Attention + GPT",
      description: "The model layer combines embeddings, learned positions, causal multi-head attention, pre-norm blocks, and a ReLU feed-forward network.",
      chips: ["Attention", "Causal mask", "LayerNorm", "GPT", "LM logits"],
      note: "src/attention.rs / src/inference.rs",
    },
    zh: {
      index: "02 / 模型核心",
      title: "Attention + GPT",
      description: "模型层结合嵌入、可学习的位置编码、因果多头注意力、Pre-Norm 模块与 ReLU 前馈网络。",
      chips: ["注意力", "因果掩码", "层归一化", "GPT", "语言模型 logits"],
      note: "src/attention.rs / src/inference.rs",
    },
  },
  python: {
    en: {
      index: "03 / INTERFACE",
      title: "PyO3 + Training",
      description: "PyO3 exposes Tensor, TensorTape, and a cached GPT wrapper; PyTorch trainers provide character-level and BPE experiment paths.",
      chips: ["PyO3", "Maturin", "PyTorch", "BPE", "PyGptWeights"],
      note: "src/python.rs / python/train_bpe_gpt.py",
    },
    zh: {
      index: "03 / 接口层",
      title: "PyO3 + 训练",
      description: "PyO3 将 Tensor、TensorTape 与带缓存的 GPT 封装暴露给 Python；PyTorch 训练器提供字符级与 BPE 实验流程。",
      chips: ["PyO3", "Maturin", "PyTorch", "BPE", "PyGptWeights"],
      note: "src/python.rs / python/train_bpe_gpt.py",
    },
  },
  inference: {
    en: {
      index: "04 / DEPLOYMENT",
      title: "Export + Cached Inference",
      description: "Exported JSON weights feed a full-sequence Rust path or the Metal-backed incremental PyGptWeights API, which retains per-layer KV state.",
      chips: ["JSON weights", "Full sequence", "KV cache", "Apple Metal", "Flask demo"],
      note: "src/inference.rs / src/fast_inference.rs",
    },
    zh: {
      index: "04 / 部署层",
      title: "权重导出与缓存推理",
      description: "导出的 JSON 权重可供 Rust 全序列路径或基于 Metal 的增量 PyGptWeights API 使用；后者会保留每层 KV 状态。",
      chips: ["JSON 权重", "全序列", "KV Cache", "Apple Metal", "Flask 演示"],
      note: "src/inference.rs / src/fast_inference.rs",
    },
  },
};

const header = document.getElementById("site-header");
const mobileTrigger = document.getElementById("mobile-trigger");
const navLinks = [...document.querySelectorAll(".nav-menu a")];
const themeToggle = document.getElementById("theme-toggle");
const langSwitch = document.getElementById("lang-switch");
const toast = document.getElementById("toast");

function applyTheme() {
  const isLight = state.theme === "light";
  document.body.classList.toggle("dark-mode", !isLight);
  themeToggle.textContent = translations[state.lang][
    isLight ? "theme-dark" : "theme-light"
  ];
  themeToggle.setAttribute(
    "aria-label",
    translations[state.lang][isLight ? "theme-to-dark" : "theme-to-light"],
  );
  document.querySelector('meta[name="theme-color"]').content =
    isLight ? "#f6f2e9" : "#191815";
}

function updateFeatureCount() {
  const visible = featureItems.filter((item) => !item.hidden).length;
  featureCount.textContent = translations[state.lang]["module-count"](visible);
}

function applyLanguage() {
  const dictionary = translations[state.lang];
  document.documentElement.lang = state.lang === "en" ? "en" : "zh-CN";
  document.title = dictionary["page-title"];
  document.querySelector('meta[name="description"]').content =
    dictionary["page-description"];
  document.querySelectorAll("[data-i18n]").forEach((element) => {
    const translation = dictionary[element.dataset.i18n];
    if (translation) element.textContent = translation;
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((element) => {
    element.placeholder = dictionary[element.dataset.i18nPlaceholder];
  });
  document.querySelectorAll("[data-i18n-aria]").forEach((element) => {
    element.setAttribute("aria-label", dictionary[element.dataset.i18nAria]);
  });
  langSwitch.textContent = state.lang === "en" ? "中" : "EN";
  langSwitch.setAttribute(
    "aria-label",
    dictionary[state.lang === "en" ? "lang-to-zh" : "lang-to-en"],
  );
  updateFeatureCount();
  applyTheme();
  const selectedArch = document.querySelector(".arch-btn.is-selected");
  renderArch(selectedArch ? selectedArch.dataset.arch : "tensor");
}

mobileTrigger.addEventListener("click", () => {
  const isOpen = header.classList.toggle("is-open");
  mobileTrigger.setAttribute("aria-expanded", String(isOpen));
});

navLinks.forEach((link) => {
  link.addEventListener("click", () => {
    navLinks.forEach((item) => item.classList.remove("is-active"));
    link.classList.add("is-active");
    header.classList.remove("is-open");
    mobileTrigger.setAttribute("aria-expanded", "false");
  });
});

themeToggle.addEventListener("click", () => {
  state.theme = state.theme === "dark" ? "light" : "dark";
  applyTheme();
});

langSwitch.addEventListener("click", () => {
  state.lang = state.lang === "en" ? "zh" : "en";
  applyLanguage();
});

const featureSearch = document.getElementById("feature-search");
const featureItems = [...document.querySelectorAll(".feature-item")];
const featureCount = document.getElementById("feature-count");

featureSearch.addEventListener("input", () => {
  const query = featureSearch.value.trim().toLowerCase();
  let visible = 0;
  featureItems.forEach((item) => {
    const matches = item.dataset.search.includes(query) ||
      item.textContent.toLowerCase().includes(query);
    item.hidden = !matches;
    if (matches) visible += 1;
  });
  featureCount.textContent = translations[state.lang]["module-count"](visible);
});

const archDetail = document.getElementById("arch-detail");
const archButtons = [...document.querySelectorAll(".arch-btn")];

function renderArch(key) {
  const data = archData[key][state.lang];
  archDetail.innerHTML = `
    <span class="feature-index">${data.index}</span>
    <h3>${data.title}</h3>
    <p>${data.description}</p>
    <div class="arch-chips">${data.chips.map((chip) => `<span>${chip}</span>`).join("")}</div>
    <div class="arch-note">${data.note}</div>
  `;
}

archButtons.forEach((button) => {
  button.addEventListener("click", () => {
    archButtons.forEach((item) => item.classList.remove("is-selected"));
    button.classList.add("is-selected");
    renderArch(button.dataset.arch);
  });
});

renderArch("tensor");

document.querySelectorAll("[data-copy]").forEach((button) => {
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(button.dataset.copy);
      toast.textContent = translations[state.lang].copied;
    } catch {
      toast.textContent = translations[state.lang]["copy-unavailable"];
    }
    toast.classList.add("is-visible");
    window.setTimeout(() => toast.classList.remove("is-visible"), 1800);
  });
});

const sections = [...document.querySelectorAll("main section[id], main[id]")];
const observer = new IntersectionObserver(
  (entries) => {
    const visible = entries
      .filter((entry) => entry.isIntersecting)
      .sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
    if (!visible) return;
    navLinks.forEach((link) => {
      link.classList.toggle(
        "is-active",
        link.getAttribute("href") === `#${visible.target.id}`,
      );
    });
  },
  { rootMargin: "-20% 0px -65%", threshold: [0.1, 0.25, 0.5] },
);

sections.forEach((section) => observer.observe(section));

applyLanguage();
