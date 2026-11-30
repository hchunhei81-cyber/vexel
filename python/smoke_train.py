import random
import vexel
from gpt import GPTConfig, init_params, forward
from optim import AdamW

def main():
    cfg = GPTConfig(vocab=64, seq_len=32, d_model=32, n_layers=2, n_heads=2)
    params = init_params(cfg, seed=0)
    opt = AdamW(params, lr=1e-3)

    random.seed(0)
    for step in range(500):
        # 随机 token（Day 8 换真数据）
        T = cfg.seq_len
        tokens = [random.randint(0, cfg.vocab - 1) for _ in range(T + 1)]
        x = tokens[:T]
        targets = tokens[1:T + 1]

        tape = vexel.TensorTape()
        logits_idx = forward(tape, x, params, cfg)
        loss_idx = tape.softmax_ce(logits_idx, targets)
        loss = tape.data(loss_idx).tolist()[0][0]
        tape.backward(loss_idx)

        # 收集梯度
        grads = {}
        # 需要知道每个参数的节点索引——forward 里返回了，但没保存
        # 简化：forward 返回 (logits_idx, param_nodes dict)
        # 这里先不做，看下一轮的接口调整

        if step % 50 == 0:
            print(f"step {step:4d} loss {loss:.4f}")

if __name__ == "__main__":
    main()