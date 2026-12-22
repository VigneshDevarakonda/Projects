# Vgpt — GPT from Scratch

**Vgpt** (Vignesh's GPT) is a decoder-only transformer language model built
from scratch in pure Python + NumPy — including its own tiny autograd
engine. No PyTorch, no TensorFlow. Every gradient that trains this model
flows through code in this repo.

## Architecture

```
text ──► CharTokenizer (1 char = 1 token)
              │  ids
              ▼
   token embedding + positional embedding
              │
              ▼
   ┌──────────────────────────────┐   × N layers
   │ LayerNorm                    │
   │ Multi-head causal attention  │──► residual add
   │ LayerNorm                    │
   │ MLP (d → 4d → d, ReLU)       │──► residual add
   └──────────────────────────────┘
              │
              ▼
   final LayerNorm ──► linear head ──► logits over vocab
              │
              ▼
   softmax cross-entropy loss (training)
   temperature + top-k sampling (generation)
```

Default config: `d_model=64`, 4 heads, 2 layers, block size 32 —
about 110K parameters, trains on CPU in seconds.

## What's inside

| File | What it does |
|---|---|
| `vgpt/autograd.py` | Reverse-mode autograd over NumPy: matmul, broadcast add, ReLU, transpose, embedding lookup, layer norm, attention softmax, cross-entropy |
| `vgpt/tokenizer.py` | Character-level tokenizer |
| `vgpt/model.py` | `VGPT` transformer, `Adam` optimizer, training loop, generation, save/load |
| `vgpt/cli.py` | `train` and `generate` commands |
| `data/sample.txt` | Small original training text bundled for the demo |
| `tests/test_vgpt.py` | Tokenizer, attention/causality, training, generation, checkpoint tests |

## Run it

```bash
pip install numpy          # only dependency
cd vgpt

# train on the bundled sample text (300 steps, seconds on CPU)
python -m vgpt.cli train

# generate from the saved checkpoint
python -m vgpt.cli generate --prompt "the rocket " --tokens 200

# train on your own text, bigger model
python -m vgpt.cli train --data mytext.txt --steps 1000 \
    --d-model 128 --heads 8 --layers 4 --block 64
```

Training prints loss as it drops, saves `vgpt.pkl`, and shows a sample.
Generation supports `--temperature` (creativity) and `--top-k` sampling.

## How training works

1. Random windows of `block_size` characters are sampled from the text.
2. The model predicts the next character at every position.
3. Softmax cross-entropy measures how wrong the guesses are.
4. The autograd engine backpropagates gradients to every parameter.
5. Adam updates the weights (with gradient clipping).

## Tests

```bash
python -m unittest discover -s tests -v
```

Covers tokenizer roundtrip, attention weights summing to 1, causal
masking (no peeking at future tokens), forward shapes, loss decreasing
when overfitting a tiny corpus, generation length, and save/load
checkpoint equality.

## Ideas to extend

- Byte-pair encoding (BPE) tokenizer instead of characters
- Weight tying between token embedding and output head
- GELU, dropout, learning-rate schedule with warmup
- Train on a larger corpus and watch real words emerge
