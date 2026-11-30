import math
import random
import vexel

class GPTConfig:
    def __init__(self, vocab=64, seq_len=32, d_model=32, n_layers=2, n_heads=2):
        self.vocab = vocab
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ffn_mult = 4   # FFN 中间维度 = ffn_mult * d_model
        self.eps = 1e-5

def init_params(cfg, seed=0):
    """返回 dict: param_name -> Tensor"""
    random.seed(seed)
    d = cfg.d_model
    ff = cfg.ffn_mult * d
    def rand(r, c, scale):
        return vexel.Tensor([[random.uniform(-scale, scale) for _ in range(c)] for _ in range(r)])
    def zeros(r, c):
        return vexel.Tensor.zeros(r, c)

    params = {
        "tok_embed": rand(cfg.vocab, d, 0.02),
        "pos_embed": rand(cfg.seq_len, d, 0.02),
        "ln_f_gamma": vexel.Tensor([[1.0] * d]),
        "ln_f_beta": zeros(1, d),
        "lm_head": rand(d, cfg.vocab, 0.02),
    }
    for i in range(cfg.n_layers):
        p = f"layer{i}."
        params[f"{p}wq"] = rand(d, d, 0.02)
        params[f"{p}wk"] = rand(d, d, 0.02)
        params[f"{p}wv"] = rand(d, d, 0.02)
        params[f"{p}wo"] = rand(d, d, 0.02)
        params[f"{p}ln1_gamma"] = vexel.Tensor([[1.0] * d])
        params[f"{p}ln1_beta"] = zeros(1, d)
        params[f"{p}w1"] = rand(d, ff, 0.02)
        params[f"{p}b1"] = zeros(1, ff)
        params[f"{p}w2"] = rand(ff, d, 0.02)
        params[f"{p}b2"] = zeros(1, d)
        params[f"{p}ln2_gamma"] = vexel.Tensor([[1.0] * d])
        params[f"{p}ln2_beta"] = zeros(1, d)
    return params

def forward(tape, tokens, params, cfg):
    """tokens: list[int]，返回 logits 节点索引 (T, vocab)"""
    T = len(tokens)
    assert T <= cfg.seq_len

    # embedding
    tok_table = tape.leaf(params["tok_embed"])
    x = tape.gather_rows(tok_table, tokens)              # (T, D)
    pos_table = tape.leaf(params["pos_embed"])
    pos = tape.gather_rows(pos_table, list(range(T)))    # (T, D)
    x = tape.add(x, pos)

    # N 层 transformer block
    for i in range(cfg.n_layers):
        p = f"layer{i}."
        # --- attention 子层 ---
        ln1_g = tape.leaf(params[f"{p}ln1_gamma"])
        ln1_b = tape.leaf(params[f"{p}ln1_beta"])
        x_norm = tape.layernorm(x, ln1_g, ln1_b, cfg.eps)

        wq = tape.leaf(params[f"{p}wq"])
        wk = tape.leaf(params[f"{p}wk"])
        wv = tape.leaf(params[f"{p}wv"])
        wo = tape.leaf(params[f"{p}wo"])
        q = tape.matmul(x_norm, wq)
        k = tape.matmul(x_norm, wk)
        v = tape.matmul(x_norm, wv)

        # 多头：split -> H 个单头 attention -> concat -> wo
        q_parts = tape.split_cols(q, cfg.n_heads)
        k_parts = tape.split_cols(k, cfg.n_heads)
        v_parts = tape.split_cols(v, cfg.n_heads)
        head_outs = []
        for h in range(cfg.n_heads):
            # 单头 causal attention
            t_ = T
            d_head = cfg.d_model // cfg.n_heads
            scale = 1.0 / math.sqrt(d_head)
            kt = tape.transpose(k_parts[h])
            qkt = tape.matmul(q_parts[h], kt)
            scaled = tape.scale(qkt, scale)
            mask = tape.leaf(vexel.Tensor([[0.0 if j <= i else float('-inf') for j in range(t_)] for i in range(t_)]))
            masked = tape.add(scaled, mask)
            attn = tape.softmax(masked)
            head_outs.append(tape.matmul(attn, v_parts[h]))
        concat = tape.concat_cols(head_outs)
        attn_out = tape.matmul(concat, wo)
        x = tape.add(x, attn_out)

        # --- FFN 子层 ---
        ln2_g = tape.leaf(params[f"{p}ln2_gamma"])
        ln2_b = tape.leaf(params[f"{p}ln2_beta"])
        x_norm2 = tape.layernorm(x, ln2_g, ln2_b, cfg.eps)
        w1 = tape.leaf(params[f"{p}w1"])
        b1 = tape.leaf(params[f"{p}b1"])
        w2 = tape.leaf(params[f"{p}w2"])
        b2 = tape.leaf(params[f"{p}b2"])
        h_pre = tape.matmul(x_norm2, w1)
        h_bias = tape.add(h_pre, b1)
        h_act = tape.relu(h_bias)
        f_pre = tape.matmul(h_act, w2)
        f_out = tape.add(f_pre, b2)
        x = tape.add(x, f_out)

    # final LN + LM head
    lnf_g = tape.leaf(params["ln_f_gamma"])
    lnf_b = tape.leaf(params["ln_f_beta"])
    x = tape.layernorm(x, lnf_g, lnf_b, cfg.eps)
    lm_head = tape.leaf(params["lm_head"])
    logits = tape.matmul(x, lm_head)
    return logits

def generate(tape_factory, params, cfg, prompt_tokens, max_new=10):
    """贪心生成"""
    tokens = list(prompt_tokens)
    for _ in range(max_new):
        tape = tape_factory()
        logits_idx = forward(tape, tokens[-cfg.seq_len:], params, cfg)
        logits = tape.data(logits_idx).tolist()
        next_token = max(range(cfg.vocab), key=lambda j: logits[-1][j])
        tokens.append(next_token)
    return tokens