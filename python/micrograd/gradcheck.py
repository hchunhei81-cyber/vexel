# python/micrograd/gradcheck.py
from .value import Value

def grad_check(f, xs, eps=1e-6, tol=1e-5):
    """f: list[Value] -> Value；xs: list[float]"""
    inputs = [Value(x) for x in xs]
    out = f(inputs)
    out.backward()

    ok = True
    for i in range(len(xs)):
        xp = xs.copy(); xp[i] += eps
        xm = xs.copy(); xm[i] -= eps
        # Rebuild the graph for each numerical estimate to avoid reusing gradients from the first pass.
        fp = f([Value(v) for v in xp]).data
        fm = f([Value(v) for v in xm]).data
        num = (fp - fm) / (2 * eps)
        ana = inputs[i].grad
        err = abs(ana - num)
        flag = "OK" if err < tol else "FAIL"
        ok &= err < tol
        print(f"[{flag}] i={i} x={xs[i]:+.4f} ana={ana:+.8f} num={num:+.8f} err={err:.2e}")
    return ok

if __name__ == "__main__":
    # f(a,b) = tanh(a*b + a)
    grad_check(lambda v: (v[0] * v[1] + v[0]).tanh(), [0.5, -1.3])
    # f(a,b,c) = (a*b + c)**2 * tanh(a)
    grad_check(lambda v: ((v[0] * v[1] + v[2]) ** 2) * v[0].tanh(), [0.3, -0.7, 1.1])