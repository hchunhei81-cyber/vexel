class AdamW:
    def __init__(self, params_dict, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.m = {k: [[0.0] * len(row) for row in v.tolist()] for k, v in params_dict.items()}
        self.v = {k: [[0.0] * len(row) for row in v.tolist()] for k, v in params_dict.items()}
        self.t = 0

    def step(self, grads_dict, params_dict):
        """grads_dict: name -> Tensor (grad); params_dict: name -> Tensor (param)"""
        self.t += 1
        for name, param in params_dict.items():
            if name not in grads_dict:
                continue
            p = param.tolist()
            g = grads_dict[name].tolist()
            m = self.m[name]
            v = self.v[name]
            for i in range(len(p)):
                for j in range(len(p[0])):
                    # weight decay
                    p[i][j] -= self.lr * self.wd * p[i][j]
                    # adam
                    m[i][j] = self.b1 * m[i][j] + (1 - self.b1) * g[i][j]
                    v[i][j] = self.b2 * v[i][j] + (1 - self.b2) * g[i][j] ** 2
                    m_hat = m[i][j] / (1 - self.b1 ** self.t)
                    v_hat = v[i][j] / (1 - self.b2 ** self.t)
                    p[i][j] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)
            params_dict[name] = vexel.Tensor(p)