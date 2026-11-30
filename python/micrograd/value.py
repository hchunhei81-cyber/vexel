# python/micrograd/value.py
import math

class Value:
    __slots__ = ("data", "grad", "_prev", "_op", "_backward")

    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._prev = _children          # tuple，允许重复：x + x 要传播两次
        self._op = _op
        self._backward = lambda: None   # 叶子节点无操作

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad  += out.grad      # += 而不是 =：同一节点多路径必须累加
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad  += out.grad * other.data   # 局部导数乘上游梯度
            other.grad += out.grad * self.data
        out._backward = _backward
        return out

    def __pow__(self, p):
        assert isinstance(p, (int, float))
        out = Value(self.data ** p, (self,), f"**{p}")
        def _backward():
            self.grad += out.grad * p * (self.data ** (p - 1))
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")
        def _backward():
            self.grad += out.grad * (1 - t * t)    # d tanh / dx = 1 - tanh²
        out._backward = _backward
        return out

    def __neg__(self):     return self * -1
    def __sub__(self, o):  return self + (-o)
    def __radd__(self, o): return self + o
    def __rmul__(self, o): return self * o

    def backward(self):
        # 拓扑排序：先子后父，反向时父先子后
        topo, visited = [], set()
        def build(v):
            if v not in visited:          # 默认 hash 基于 id，identity 去重
                visited.add(v)
                for c in v._prev:
                    build(c)
                topo.append(v)
        build(self)
        self.grad = 1.0                   # dL/dL = 1
        for v in reversed(topo):
            v._backward()