"""A tiny reverse-mode autograd engine over NumPy arrays.

Just enough operations to train a transformer: matmul, broadcast add,
elementwise mul, ReLU, transpose, embedding lookup, layer norm and a
fused softmax cross-entropy. Written from scratch for learning.
"""
import numpy as np


class Tensor:
    __slots__ = ("data", "grad", "_backward", "_prev")

    def __init__(self, data, _prev=()):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = set(_prev)

    @property
    def shape(self):
        return self.data.shape

    def backward(self):
        topo, seen = [], set()

        def build(t):
            if t not in seen:
                seen.add(t)
                for p in t._prev:
                    build(p)
                topo.append(t)

        build(self)
        self.grad = np.ones_like(self.data)
        for t in reversed(topo):
            t._backward()

    # ---- ops ----
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other))

        def _backward():
            self.grad += _unbroadcast(out.grad, self.shape)
            other.grad += _unbroadcast(out.grad, other.shape)

        out._backward = _backward
        return out

    __radd__ = __add__

    def __mul__(self, other):
        if np.isscalar(other):
            out = Tensor(self.data * other, (self,))
            out._backward = lambda: setattr(
                self, "grad", self.grad + out.grad * other)
            return out
        out = Tensor(self.data * other.data, (self, other))

        def _backward():
            self.grad += _unbroadcast(out.grad * other.data, self.shape)
            other.grad += _unbroadcast(out.grad * self.data, other.shape)

        out._backward = _backward
        return out

    __rmul__ = __mul__

    def matmul(self, other):
        out = Tensor(self.data @ other.data, (self, other))

        def _backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        out._backward = _backward
        return out

    __matmul__ = matmul

    def transpose(self):
        out = Tensor(self.data.T, (self,))
        out._backward = lambda: setattr(
            self, "grad", self.grad + out.grad.T)
        return out

    @property
    def T(self):
        return self.transpose()

    def relu(self):
        mask = self.data > 0
        out = Tensor(self.data * mask, (self,))
        out._backward = lambda: setattr(
            self, "grad", self.grad + out.grad * mask)
        return out

    def layer_norm(self, gamma, beta, eps=1e-5):
        x = self.data
        mu = x.mean(axis=1, keepdims=True)
        xc = x - mu
        var = (xc ** 2).mean(axis=1, keepdims=True)
        inv = 1.0 / np.sqrt(var + eps)
        xhat = xc * inv
        out = Tensor(xhat * gamma.data + beta.data, (self, gamma, beta))

        def _backward():
            g = out.grad
            gamma.grad += (g * xhat).sum(axis=0, keepdims=True)
            beta.grad += g.sum(axis=0, keepdims=True)
            dxhat = g * gamma.data
            n = x.shape[1]
            dx = inv / n * (n * dxhat - dxhat.sum(axis=1, keepdims=True)
                            - xhat * (dxhat * xhat).sum(axis=1, keepdims=True))
            self.grad += dx

        out._backward = _backward
        return out


def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, dim in enumerate(shape):
        if dim == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad.reshape(shape)


def embedding(ids, weight):
    """ids: list[int] -> Tensor (len(ids), d) gathering rows of weight."""
    ids = np.asarray(ids)
    out = Tensor(weight.data[ids], (weight,))

    def _backward():
        np.add.at(weight.grad, ids, out.grad)

    out._backward = _backward
    return out


def softmax_rows(x):
    """Plain NumPy row softmax (used inside attention / generation)."""
    z = x - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def attention_weights(scores):
    """Differentiable softmax over rows of a Tensor (T, T)."""
    p = softmax_rows(scores.data)
    out = Tensor(p, (scores,))

    def _backward():
        # dL/ds = p * (dL/dp - sum(dL/dp * p))
        g = out.grad
        scores.grad += p * (g - (g * p).sum(axis=1, keepdims=True))

    out._backward = _backward
    return out


def cross_entropy(logits, targets):
    """Mean softmax cross-entropy. logits Tensor (T, V), targets list[int]."""
    targets = np.asarray(targets)
    p = softmax_rows(logits.data)
    t = len(targets)
    loss = -np.log(p[np.arange(t), targets] + 1e-12).mean()
    out = Tensor(np.array(loss), (logits,))

    def _backward():
        g = p.copy()
        g[np.arange(t), targets] -= 1.0
        logits.grad += g / t * out.grad

    out._backward = _backward
    return out
