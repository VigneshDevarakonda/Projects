"""Vgpt: a decoder-only transformer (GPT) from scratch.

Token + positional embeddings -> N blocks of
[LayerNorm -> multi-head causal self-attention -> residual ->
 LayerNorm -> MLP -> residual] -> final LayerNorm -> vocab head.
All gradients flow through the tiny autograd engine in autograd.py.
"""
import json
import math
import pickle

import numpy as np

from .autograd import Tensor, attention_weights, cross_entropy, embedding


class VGPTConfig:
    def __init__(self, vocab_size, block_size=32, d_model=64, n_head=4,
                 n_layer=2, d_mlp=None):
        assert d_model % n_head == 0
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.d_model = d_model
        self.n_head = n_head
        self.n_layer = n_layer
        self.d_mlp = d_mlp or 4 * d_model

    def to_dict(self):
        return vars(self).copy()


class VGPT:
    def __init__(self, config, seed=42):
        self.cfg = config
        rng = np.random.default_rng(seed)
        d, dh, dm = config.d_model, config.d_model // config.n_head, config.d_mlp
        s = 0.02  # GPT-2 style init scale
        p = {}

        def w(name, shape, scale=s):
            p[name] = Tensor(rng.normal(0, scale, shape))

        def zeros(name, shape):
            p[name] = Tensor(np.zeros(shape))

        def ones(name, shape):
            p[name] = Tensor(np.ones(shape))

        w("tok_emb", (config.vocab_size, d), 0.05)
        w("pos_emb", (config.block_size, d), 0.05)
        for i in range(config.n_layer):
            pre = f"blocks.{i}."
            ones(pre + "ln1.g", (1, d)); zeros(pre + "ln1.b", (1, d))
            for h in range(config.n_head):
                hp = pre + f"attn.h{h}."
                w(hp + "wq", (d, dh)); w(hp + "wk", (d, dh)); w(hp + "wv", (d, dh))
                w(hp + "wo", (dh, d))
            ones(pre + "ln2.g", (1, d)); zeros(pre + "ln2.b", (1, d))
            w(pre + "mlp.w1", (d, dm)); zeros(pre + "mlp.b1", (1, dm))
            w(pre + "mlp.w2", (dm, d)); zeros(pre + "mlp.b2", (1, d))
        ones("lnf.g", (1, d)); zeros("lnf.b", (1, d))
        w("head", (d, config.vocab_size))
        zeros("head_b", (1, config.vocab_size))
        self.params = p

    # ---------- forward ----------
    def _attention(self, x, pre):
        """x: Tensor (T, d). Returns Tensor (T, d). Causal multi-head."""
        T = x.shape[0]
        dh = self.cfg.d_model // self.cfg.n_head
        mask = np.triu(np.full((T, T), -1e9), k=1)
        out = None
        for h in range(self.cfg.n_head):
            hp = pre + f"attn.h{h}."
            q = x @ self.params[hp + "wq"]
            k = x @ self.params[hp + "wk"]
            v = x @ self.params[hp + "wv"]
            scores = (q @ k.T) * (1.0 / math.sqrt(dh)) + Tensor(mask)
            attn = attention_weights(scores)          # (T, T)
            head_out = (attn @ v) @ self.params[hp + "wo"]  # (T, d)
            out = head_out if out is None else out + head_out
        return out

    def forward(self, ids):
        """ids: list[int] length T <= block_size -> logits Tensor (T, vocab)."""
        ids = list(ids)[-self.cfg.block_size:]
        x = embedding(ids, self.params["tok_emb"]) + \
            embedding(list(range(len(ids))), self.params["pos_emb"])
        for i in range(self.cfg.n_layer):
            pre = f"blocks.{i}."
            h = x.layer_norm(self.params[pre + "ln1.g"], self.params[pre + "ln1.b"])
            x = x + self._attention(h, pre)
            h = x.layer_norm(self.params[pre + "ln2.g"], self.params[pre + "ln2.b"])
            mlp = ((h @ self.params[pre + "mlp.w1"] + self.params[pre + "mlp.b1"]).relu()
                   @ self.params[pre + "mlp.w2"] + self.params[pre + "mlp.b2"])
            x = x + mlp
        x = x.layer_norm(self.params["lnf.g"], self.params["lnf.b"])
        return x @ self.params["head"] + self.params["head_b"]

    def loss(self, ids, targets):
        return cross_entropy(self.forward(ids), targets)

    def num_params(self):
        return sum(p.data.size for p in self.params.values())

    # ---------- generation ----------
    def generate(self, prompt_ids, max_new_tokens=100, temperature=0.8,
                 top_k=10, seed=None):
        rng = np.random.default_rng(seed)
        ids = list(prompt_ids) or [0]
        for _ in range(max_new_tokens):
            logits = self.forward(ids[-self.cfg.block_size:]).data[-1]
            logits = logits / max(temperature, 1e-6)
            if top_k:
                kth = np.sort(logits)[-min(top_k, len(logits))]
                logits = np.where(logits < kth, -1e9, logits)
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            ids.append(int(rng.choice(len(probs), p=probs)))
        return ids

    # ---------- persistence ----------
    def save(self, path, vocab=None):
        with open(path, "wb") as f:
            pickle.dump({
                "config": self.cfg.to_dict(),
                "vocab": vocab,
                "params": {k: v.data for k, v in self.params.items()},
            }, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            ckpt = pickle.load(f)
        model = cls(VGPTConfig(**ckpt["config"]))
        for k, v in ckpt["params"].items():
            model.params[k] = Tensor(v)
        return model, ckpt.get("vocab")

    def save_json(self, path, vocab=None):
        with open(path, "w") as f:
            json.dump({
                "config": self.cfg.to_dict(),
                "vocab": vocab,
                "params": {k: v.data.tolist() for k, v in self.params.items()},
            }, f)


class Adam:
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0):
        self.params = params
        self.lr, self.betas, self.eps, self.wd = lr, betas, eps, weight_decay
        self.m = {k: np.zeros_like(v.data) for k, v in params.items()}
        self.v = {k: np.zeros_like(v.data) for k, v in params.items()}
        self.t = 0

    def zero_grad(self):
        for p in self.params.values():
            p.grad = np.zeros_like(p.data)

    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for k, p in self.params.items():
            g = p.grad + self.wd * p.data
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g ** 2
            mhat = self.m[k] / (1 - b1 ** self.t)
            vhat = self.v[k] / (1 - b2 ** self.t)
            p.data -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


def train(model, data_ids, steps=300, batch_size=8, lr=3e-3, seed=0,
          log_every=50):
    """Random-window training; returns list of (step, mean_batch_loss)."""
    rng = np.random.default_rng(seed)
    opt = Adam(model.params, lr=lr)
    block = model.cfg.block_size
    history = []
    for step in range(1, steps + 1):
        opt.zero_grad()
        total = 0.0
        for _ in range(batch_size):
            i = int(rng.integers(0, len(data_ids) - block - 1))
            chunk = data_ids[i:i + block + 1]
            loss = model.loss(chunk[:-1], chunk[1:])
            # scale grads by 1/batch via loss value trick: backward on loss/batch
            (loss * (1.0 / batch_size)).backward()
            total += float(loss.data)
        # grad clipping by global norm
        norm = math.sqrt(sum((p.grad ** 2).sum() for p in model.params.values()))
        if norm > 1.0:
            for p in model.params.values():
                p.grad /= norm
        opt.step()
        if step % log_every == 0 or step == 1:
            history.append((step, total / batch_size))
    return history
