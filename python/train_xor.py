import vexel

def main():
    # XOR data.
    X = vexel.Tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    targets = [0, 1, 1, 0]

    # Initialize weights using Python's random module with a fixed seed.
    import random
    random.seed(1)
    def rand_mat(r, c, scale=1.0):
        return vexel.Tensor([[random.uniform(-0.5, 0.5) * scale for _ in range(c)] for _ in range(r)])

    w1_val = rand_mat(2, 8)
    b1_val = vexel.Tensor.zeros(1, 8)
    w2_val = rand_mat(8, 2)
    b2_val = vexel.Tensor.zeros(1, 2)

    lr = 0.5
    for step in range(2000):
        tape = vexel.TensorTape()
        w1 = tape.leaf(w1_val)
        b1 = tape.leaf(b1_val)
        w2 = tape.leaf(w2_val)
        b2 = tape.leaf(b2_val)
        xn = tape.leaf(X)

        z1 = tape.matmul(xn, w1)
        h_pre = tape.add(z1, b1)
        h = tape.tanh(h_pre)
        z2 = tape.matmul(h, w2)
        logits = tape.add(z2, b2)
        loss = tape.softmax_ce(logits, targets)

        tape.backward(loss)

        g_w1 = tape.grad(w1).tolist()
        g_b1 = tape.grad(b1).tolist()
        g_w2 = tape.grad(w2).tolist()
        g_b2 = tape.grad(b2).tolist()
        del tape

        # SGD
        def sgd(param, grad, lr):
            p, g = param.tolist(), grad
            for i in range(len(p)):
                for j in range(len(p[0])):
                    p[i][j] -= lr * g[i][j]
            return vexel.Tensor(p)

        w1_val = sgd(w1_val, g_w1, lr)
        b1_val = sgd(b1_val, g_b1, lr)
        w2_val = sgd(w2_val, g_w2, lr)
        b2_val = sgd(b2_val, g_b2, lr)

        if step % 200 == 0:
            # Evaluate the loss.
            tape = vexel.TensorTape()
            w1 = tape.leaf(w1_val); b1 = tape.leaf(b1_val)
            w2 = tape.leaf(w2_val); b2 = tape.leaf(b2_val)
            xn = tape.leaf(X)
            h = tape.tanh(tape.add(tape.matmul(xn, w1), b1))
            logits = tape.add(tape.matmul(h, w2), b2)
            loss_idx = tape.softmax_ce(logits, targets)
            print(f"step {step:4d} loss {tape.data(loss_idx).tolist()[0][0]:.6f}")

    # Final predictions.
    tape = vexel.TensorTape()
    w1 = tape.leaf(w1_val); b1 = tape.leaf(b1_val)
    w2 = tape.leaf(w2_val); b2 = tape.leaf(b2_val)
    xn = tape.leaf(X)
    h = tape.tanh(tape.add(tape.matmul(xn, w1), b1))
    logits = tape.add(tape.matmul(h, w2), b2)
    logits_data = tape.data(logits).tolist()
    preds = [max(range(2), key=lambda j: row[j]) for row in logits_data]
    print("predictions:", preds)
    assert preds == [0, 1, 1, 0], f"wrong: {preds}"

if __name__ == "__main__":
    main()