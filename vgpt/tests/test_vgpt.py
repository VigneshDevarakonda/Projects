import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vgpt import VGPT, VGPTConfig, CharTokenizer, train
from vgpt.autograd import Tensor, attention_weights

TEXT = "the rocket lands on the pad. the model learns.\n" * 20


def tiny_model():
    tok = CharTokenizer(TEXT)
    cfg = VGPTConfig(tok.vocab_size, block_size=16, d_model=32, n_head=4,
                     n_layer=2)
    return tok, VGPT(cfg, seed=0)


class TestTokenizer(unittest.TestCase):
    def test_roundtrip(self):
        tok = CharTokenizer(TEXT)
        self.assertEqual(tok.decode(tok.encode(TEXT)), TEXT)

    def test_unknown_chars_skipped(self):
        tok = CharTokenizer("abc")
        self.assertEqual(tok.decode(tok.encode("aXbYc")), "abc")


class TestAttention(unittest.TestCase):
    def test_weights_rows_sum_to_one(self):
        scores = Tensor(np.random.default_rng(0).normal(size=(8, 8)))
        w = attention_weights(scores).data
        np.testing.assert_allclose(w.sum(axis=1), np.ones(8), atol=1e-9)

    def test_causal_mask_blocks_future(self):
        # With -1e9 above diagonal, future weights are ~0.
        T = 6
        scores = np.zeros((T, T)) + np.triu(np.full((T, T), -1e9), k=1)
        w = attention_weights(Tensor(scores)).data
        self.assertTrue(np.all(np.triu(w, k=1) < 1e-6))

    def test_forward_shape(self):
        tok, model = tiny_model()
        ids = tok.encode("the rocket")[:10]
        logits = model.forward(ids)
        self.assertEqual(logits.shape, (len(ids), tok.vocab_size))


class TestTraining(unittest.TestCase):
    def test_overfit_loss_decreases(self):
        tok, model = tiny_model()
        data = tok.encode(TEXT)
        history = train(model, data, steps=60, batch_size=4, lr=5e-3,
                        log_every=20)
        losses = [loss for _, loss in history]
        self.assertLess(losses[-1], losses[0] * 0.7)

    def test_generation_length(self):
        tok, model = tiny_model()
        prompt = tok.encode("the ")
        out = model.generate(prompt, max_new_tokens=25, seed=3)
        self.assertEqual(len(out), len(prompt) + 25)
        self.assertTrue(all(0 <= i < tok.vocab_size for i in out))

    def test_save_load_roundtrip(self):
        tok, model = tiny_model()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ckpt.pkl")
            model.save(path, vocab=tok.vocab)
            loaded, vocab = VGPT.load(path)
        self.assertEqual(vocab, tok.vocab)
        ids = tok.encode("the rocket")
        np.testing.assert_allclose(model.forward(ids).data,
                                   loaded.forward(ids).data)


if __name__ == "__main__":
    unittest.main()
