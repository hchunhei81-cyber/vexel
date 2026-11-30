import math
import vexel

class AdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=0.01):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.m = {}
        self.v = {}
        for k, p in params.items():
            data = p.tolist()
            self.m[k] = [[0.0] * len(row) for row in data]
            self.v[k] = [[0.0] * len(row) for row in data]
        self.t = 0

    def step(self, grads, params):
        self.t += 1
        for name in params:
            if name not in grads:
                continue
            p = params[name].tolist()
            g = grads[name].tolist()
            m = self.m[name]
            v = self.v[name]
            for i in range(len(p)):
                for j in range(len(p[0])):
                    gi = g[i][j]
                    p[i][j] -= self.lr * self.wd * p[i][j]
                    m[i][j] = self.b1 * m[i][j] + (1 - self.b1) * gi
                    v[i][j] = self.b2 * v[i][j] + (1 - self.b2) * gi * gi
                    m_hat = m[i][j] / (1 - self.b1 ** self.t)
                    v_hat = v[i][j] / (1 - self.b2 ** self.t)
                    p[i][j] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)
            params[name] = vexel.Tensor(p)