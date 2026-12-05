import math
import random
import time
import vexel
from tokenizer import CharTokenizer
from data import load_text, get_batch, train_val_split
from gpt import GPTConfig, init_params, forward, generate
from optim import AdamW

def main():
    text = load_text("../data/shakespeare.txt")
    tok = CharTokenizer(text)
    ids = tok.encode(text)
    train_ids, val_ids = train_val_split(ids)
    print(f"text: {len(text)} chars, vocab: {tok.vocab_size}, train: {len(train_ids)}, val: {len(val_ids)}")

    cfg = GPTConfig(
        vocab=tok.vocab_size,
        seq_len=64,
        d_model=128,
        n_layers=4,
        n_heads=4,
        ffn_mult=4,
    )
    print(f"config: {cfg.__dict__}")

    random.seed(42)
    params = init_params(cfg, seed=42)
    total = 0
    for k, v in params.items():
        sh = v.shape
        total += sh[0] * sh[1]
    print(f"params: {total/1e6:.2f}M")

    opt = AdamW(params, lr=1e-3, weight_decay=0.01)

    prompt = tok.encode("ROMEO:")
    t0 = time.time()

    for step in range(3000):
        xs, ys = get_batch(train_ids, cfg.seq_len, batch_size=1)
        x, y = xs[0], ys[0]

        tape = vexel.TensorTape()
        logits_idx, pnodes = forward(tape, x, params, cfg)
        loss_idx = tape.softmax_ce(logits_idx, y)
        loss = tape.data(loss_idx).tolist()[0][0]
        tape.backward(loss_idx)

        grads = {n: tape.grad(i) for n, i in pnodes.items()}
        opt.step(grads, params)

        if step % 100 == 0 or step == 2999:
            elapsed = time.time() - t0
            # Validation loss.
            tape_v = vexel.TensorTape()
            xs_v, ys_v = get_batch(val_ids, cfg.seq_len, batch_size=1)
            logits_v, _ = forward(tape_v, xs_v[0], params, cfg)
            loss_v_idx = tape_v.softmax_ce(logits_v, ys_v[0])
            loss_v = tape_v.data(loss_v_idx).tolist()[0][0]
            print(f"step {step:4d}  train {loss:.4f}  val {loss_v:.4f}  ({elapsed:.1f}s)")

        if step == 2999 or step % 500 == 0:
            out = generate(params, cfg, prompt, max_new=80)
            print(f"  >>> {tok.decode(out)[:200]}")

    print(f"done in {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()
