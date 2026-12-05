import random
import time
import vexel
from gpt import GPTConfig, init_params, forward
from optim import AdamW

def main():
    cfg = GPTConfig(vocab=64, seq_len=32, d_model=32, n_layers=2, n_heads=2)
    params = init_params(cfg, seed=0)
    opt = AdamW(params, lr=1e-3)

    random.seed(0)
    t0 = time.time()
    for step in range(500):
        T = cfg.seq_len
        tokens = [random.randint(0, cfg.vocab - 1) for _ in range(T + 1)]
        x = tokens[:T]
        targets = tokens[1:T + 1]

        tape = vexel.TensorTape()
        logits_idx, param_nodes = forward(tape, x, params, cfg)
        loss_idx = tape.softmax_ce(logits_idx, targets)
        loss = tape.data(loss_idx).tolist()[0][0]
        tape.backward(loss_idx)

        grads = {name: tape.grad(idx) for name, idx in param_nodes.items()}
        opt.step(grads, params)
        if step == 0:
            print("=== debug step 0 ===")
            print(f"tape len: {len(tape)}")
            print(f"logits_idx: {logits_idx}, loss_idx: {loss_idx}")
            for name in ["tok_embed", "lm_head", "layer0.wq"]:
                idx = param_nodes[name]
                g = tape.grad(idx).tolist()
                norm = sum(abs(g[i][j]) for i in range(len(g)) for j in range(len(g[0])))
                print(f"  {name}: node_idx={idx}, |grad|_1={norm:.6f}")
                print(f"  loss grad: {tape.grad(loss_idx).tolist()}")
        if step % 50 == 0 or step == 499:
            elapsed = time.time() - t0
            print(f"step {step:4d}  loss {loss:.4f}  ({elapsed:.1f}s)")

    print(f"done: loss {loss:.4f} in {time.time() - t0:.1f}s")

    # Run a generation smoke test with random tokens; the output is meaningless and only the API is being tested.
    prompt = [0, 1, 2, 3]
    out = generate_debug(params, cfg, prompt, max_new=8)
    print("generated:", out)

def generate_debug(params, cfg, prompt, max_new):
    tokens = list(prompt)
    for _ in range(max_new):
        ctx = tokens[-cfg.seq_len:]
        tape = vexel.TensorTape()
        logits_idx, _ = forward(tape, ctx, params, cfg)
        logits = tape.data(logits_idx).tolist()
        next_tok = max(range(cfg.vocab), key=lambda j: logits[-1][j])
        tokens.append(next_tok)
    return tokens

if __name__ == "__main__":
    main()