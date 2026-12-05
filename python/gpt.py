import math
import random
import vexel

class GPTConfig:
    def __init__(self, vocab=64, seq_len=32, d_model=32, n_layers=2,
                 n_heads=2, ffn_mult=4, eps=1e-5):
        self.vocab = vocab
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ffn_mult = ffn_mult
        self.eps = eps

def init_params(cfg, seed=0):
    random.seed(seed)
    d = cfg.d_model
    ff = cfg.ffn_mult * d

    def rand(r, c, scale):
        return vexel.Tensor([[random.uniform(-scale, scale) for _ in range(c)]
                             for _ in range(r)])

    def zeros(r, c):
        return vexel.Tensor.zeros(r, c)

    def ones_row(d):
        return vexel.Tensor([[1.0] * d])

    params = {
        "tok_embed": rand(cfg.vocab, d, 0.1),
        "pos_embed": rand(cfg.seq_len, d, 0.1),
        "ln_f_gamma": ones_row(d),
        "ln_f_beta": zeros(1, d),
        "lm_head": rand(d, cfg.vocab, 0.1),
    }
    for i in range(cfg.n_layers):
        p = f"layer{i}."
        params[f"{p}wq"] = rand(d, d, 0.1)
        params[f"{p}wk"] = rand(d, d, 0.1)
        params[f"{p}wv"] = rand(d, d, 0.1)
        params[f"{p}wo"] = rand(d, d, 0.1)
        params[f"{p}ln1_gamma"] = ones_row(d)
        params[f"{p}ln1_beta"] = zeros(1, d)
        params[f"{p}w1"] = rand(d, ff, 0.1)
        params[f"{p}b1"] = zeros(1, ff)
        params[f"{p}w2"] = rand(ff, d, 0.1)
        params[f"{p}b2"] = zeros(1, d)
        params[f"{p}ln2_gamma"] = ones_row(d)
        params[f"{p}ln2_beta"] = zeros(1, d)
    return params

def forward(tape, tokens, params, cfg):
    """返回 (logits_idx, param_nodes)。
    param_nodes: name -> tape 节点索引，训练时用 tape.grad(idx) 取梯度。
    """
    param_nodes = {}
    def leaf(name):
        idx = tape.leaf(params[name])
        param_nodes[name] = idx
        return idx

    T = len(tokens)
    assert T <= cfg.seq_len

    # embedding
    tok_table = leaf("tok_embed")
    x = tape.gather_rows(tok_table, tokens)
    pos_table = leaf("pos_embed")
    pos = tape.gather_rows(pos_table, list(range(T)))
    x = tape.add(x, pos)

    # N transformer blocks.
    for i in range(cfg.n_layers):
        p = f"layer{i}."
        # --- attention ---
        ln1_g = leaf(f"{p}ln1_gamma")
        ln1_b = leaf(f"{p}ln1_beta")
        x_norm = tape.layernorm(x, ln1_g, ln1_b, cfg.eps)

        wq = leaf(f"{p}wq")
        wk = leaf(f"{p}wk")
        wv = leaf(f"{p}wv")
        wo = leaf(f"{p}wo")
        q = tape.matmul(x_norm, wq)
        k = tape.matmul(x_norm, wk)
        v = tape.matmul(x_norm, wv)

        q_parts = tape.split_cols(q, cfg.n_heads)
        k_parts = tape.split_cols(k, cfg.n_heads)
        v_parts = tape.split_cols(v, cfg.n_heads)

        d_head = cfg.d_model // cfg.n_heads
        scale = 1.0 / math.sqrt(d_head)
        mask_tensor = vexel.Tensor(
            [[0.0 if j <= i else float('-inf') for j in range(T)] for i in range(T)]
        )

        head_outs = []
        for h in range(cfg.n_heads):
            kt = tape.transpose(k_parts[h])
            qkt = tape.matmul(q_parts[h], kt)
            scaled = tape.scale(qkt, scale)
            mask = tape.leaf(mask_tensor)
            masked = tape.add(scaled, mask)
            attn = tape.softmax(masked)
            head_outs.append(tape.matmul(attn, v_parts[h]))

        concat = tape.concat_cols(head_outs)
        attn_out = tape.matmul(concat, wo)
        x = tape.add(x, attn_out)

        # --- FFN ---
        ln2_g = leaf(f"{p}ln2_gamma")
        ln2_b = leaf(f"{p}ln2_beta")
        x_norm2 = tape.layernorm(x, ln2_g, ln2_b, cfg.eps)
        w1 = leaf(f"{p}w1")
        b1 = leaf(f"{p}b1")
        w2 = leaf(f"{p}w2")
        b2 = leaf(f"{p}b2")
        h_pre = tape.matmul(x_norm2, w1)
        h_bias = tape.add(h_pre, b1)
        h_act = tape.relu(h_bias)
        f_pre = tape.matmul(h_act, w2)
        f_out = tape.add(f_pre, b2)
        x = tape.add(x, f_out)

    # final LN + LM head
    lnf_g = leaf("ln_f_gamma")
    lnf_b = leaf("ln_f_beta")
    x = tape.layernorm(x, lnf_g, lnf_b, cfg.eps)
    lm_head = leaf("lm_head")
    logits = tape.matmul(x, lm_head)
    return logits, param_nodes

def generate(params, cfg, prompt_tokens, max_new=20, temperature=1.0):
    """贪心生成（temperature=1）或采样"""
    tokens = list(prompt_tokens)
    for _ in range(max_new):
        ctx = tokens[-cfg.seq_len:]
        tape = vexel.TensorTape()
        logits_idx, _ = forward(tape, ctx, params, cfg)
        logits = tape.data(logits_idx).tolist()
        last = logits[-1]  # (vocab,)
        # Greedy decoding.
        next_tok = max(range(cfg.vocab), key=lambda j: last[j])
        tokens.append(next_tok)
    return tokens