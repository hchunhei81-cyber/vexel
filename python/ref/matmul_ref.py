# python/ref/matmul_ref.py
import json, numpy as np, sys

def matmul(a, b): return a @ b

def matmul_backward(a, b, grad_out):
    return grad_out @ b.T, a.T @ grad_out

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    cases = []
    for (m, n, p) in [(2, 3, 4), (5, 5, 5), (1, 8, 2)]:
        a = rng.standard_normal((m, n))
        b = rng.standard_normal((n, p))
        c = matmul(a, b)
        go = rng.standard_normal(c.shape)
        ga, gb = matmul_backward(a, b, go)
        cases.append({
            "a": a.tolist(), "b": b.tolist(), "grad_out": go.tolist(),
            "c": c.tolist(), "grad_a": ga.tolist(), "grad_b": gb.tolist(),
        })
    json.dump(cases, sys.stdout, indent=2)