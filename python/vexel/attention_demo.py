import math
import random
import vexel

def random_matrix(r, c, seed):
    random.seed(seed)
    return vexel.Tensor([[random.uniform(-0.5, 0.5) for _ in range(c)] for _ in range(r)])

def causal_mask(t):
    return vexel.Tensor([[0.0 if j <= i else float('-inf') for j in range(t)] for i in range(t)])

def attention_forward(q, k, v):
    t, d = q.shape
    scale = 1.0 / math.sqrt(d)
    tape = vexel.TensorTape()
    q_n, k_n, v_n = tape.leaf(q), tape.leaf(k), tape.leaf(v)
    kt = tape.transpose(k_n)
    qkt = tape.matmul(q_n, kt)
    scaled = tape.scale(qkt, scale)
    mask = tape.leaf(causal_mask(t))
    masked = tape.add(scaled, mask)
    attn = tape.softmax(masked)
    out = tape.matmul(attn, v_n)
    return tape, out, attn

if __name__ == "__main__":
    t, d = 4, 8
    q = random_matrix(t, d, 1)
    k = random_matrix(t, d, 2)
    v = random_matrix(t, d, 3)
    tape, out_idx, attn_idx = attention_forward(q, k, v)
    out = tape.data(out_idx).tolist()
    attn = tape.data(attn_idx).tolist()

    # Causality check.
    for i in range(t):
        for j in range(i+1, t):
            assert abs(attn[i][j]) < 1e-12, f"attn[{i}][{j}] = {attn[i][j]}"
    print("causal OK")
    print("attn row sums:", [sum(row) for row in attn])

    # Compare against NumPy.
    import numpy as np
    q_np, k_np, v_np = np.array(q.tolist()), np.array(k.tolist()), np.array(v.tolist())
    scores = q_np @ k_np.T / math.sqrt(d)
    for i in range(t):
        for j in range(i+1, t):
            scores[i, j] = -np.inf
    scores -= scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    p = exp / exp.sum(axis=1, keepdims=True)
    out_expected = p @ v_np
    err = np.abs(np.array(out) - out_expected).max()
    print(f"numpy diff: {err:.2e}")
    assert err < 1e-10, f"mismatch: {err}"
    print("attention OK")