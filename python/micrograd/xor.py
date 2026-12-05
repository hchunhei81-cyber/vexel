# python/micrograd/xor.py
import random
from .value import Value

class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)
    def __call__(self, x):
        s = self.b
        for wi, xi in zip(self.w, x):
            s = s + wi * xi
        return s.tanh()
    def params(self):
        return self.w + [self.b]

class MLP:
    def __init__(self, nin, nouts):
        sizes = [nin] + nouts
        self.layers = [[Neuron(sizes[i]) for _ in range(sizes[i+1])]
                       for i in range(len(nouts))]
    def __call__(self, x):
        for layer in self.layers:
            x = [n(x) for n in layer]
        return x
    def params(self):
        return [p for layer in self.layers for n in layer for p in n.params()]

if __name__ == "__main__":
    random.seed(0)
    model = MLP(2, [4, 4, 1])
    data = [((0., 0.), -1.), ((0., 1.), 1.), ((1., 0.), 1.), ((1., 1.), -1.)]
    lr = 0.05

    for step in range(1001):
        preds = [model(x)[0] for x, _ in data]
        loss = sum((p - Value(y)) ** 2 for p, (_, y) in zip(preds, data)) / len(data)
        loss.backward()
        for p in model.params():
            p.data -= lr * p.grad
            p.grad = 0.0                                # Clear gradients manually, equivalent to optimizer.zero_grad().
        if step % 200 == 0:
            print(f"step {step:4d} loss {loss.data:.6f}")

    for x, y in data:
        print(x, "pred", round(model(x)[0].data, 3), "target", y)