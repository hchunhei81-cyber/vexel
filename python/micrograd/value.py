# python/micrograd/value.py
import math

class Value:
    __slots__ = ("data", "grad", "_prev", "_op", "_backward")

    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._prev = _children                  # Use a tuple that allows duplicates: x + x must propagate twice.
        self._op = _op
        self._backward = lambda: None           # Leaf nodes have no backward operation.

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad  += out.grad                  # Use += instead of =: gradients from multiple paths to the same node must accumulate.
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad  += out.grad * other.data               # Multiply the local derivative by the upstream gradient.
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
        # Topological order: children before parents, so reverse traversal visits parents first.
        topo, visited = [], set()
        def build(v):
            if v not in visited:                      # The default hash uses id, so identity is used for deduplication.
                visited.add(v)
                for c in v._prev:
                    build(c)
                topo.append(v)
        build(self)
        self.grad = 1.0                   # dL/dL = 1
        for v in reversed(topo):
            v._backward()