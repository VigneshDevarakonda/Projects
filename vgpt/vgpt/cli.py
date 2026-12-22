"""CLI:  python -m vgpt.cli train | generate | demo"""
import argparse
import os
import time

from .model import VGPT, VGPTConfig, train
from .tokenizer import CharTokenizer

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "sample.txt")
CKPT = "vgpt.pkl"


def _load_text(path):
    with open(path) as f:
        return f.read()


def cmd_train(args):
    text = _load_text(args.data)
    tok = CharTokenizer(text)
    cfg = VGPTConfig(tok.vocab_size, block_size=args.block, d_model=args.d_model,
                    n_head=args.heads, n_layer=args.layers)
    model = VGPT(cfg)
    print(f"vocab={tok.vocab_size} params={model.num_params():,} "
          f"chars={len(text):,}")
    t0 = time.time()
    history = train(model, tok.encode(text), steps=args.steps,
                    batch_size=args.batch, lr=args.lr, log_every=args.log_every)
    for step, loss in history:
        print(f"step {step:5d}  loss {loss:.4f}")
    print(f"trained in {time.time() - t0:.1f}s")
    model.save(args.out, vocab=tok.vocab)
    print(f"saved -> {args.out}")
    sample = model.generate(tok.encode(args.prompt), args.tokens,
                            temperature=args.temperature, top_k=args.top_k, seed=1)
    print("\n--- sample ---")
    print(tok.decode(sample))


def cmd_generate(args):
    model, vocab = VGPT.load(args.ckpt)
    tok = CharTokenizer.from_vocab(vocab)
    ids = model.generate(tok.encode(args.prompt), args.tokens,
                         temperature=args.temperature, top_k=args.top_k,
                         seed=args.seed)
    print(tok.decode(ids))


def main():
    ap = argparse.ArgumentParser(prog="vgpt")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="train on a text file")
    tr.add_argument("--data", default=DATA)
    tr.add_argument("--out", default=CKPT)
    tr.add_argument("--steps", type=int, default=300)
    tr.add_argument("--batch", type=int, default=8)
    tr.add_argument("--lr", type=float, default=3e-3)
    tr.add_argument("--block", type=int, default=32)
    tr.add_argument("--d-model", type=int, default=64)
    tr.add_argument("--heads", type=int, default=4)
    tr.add_argument("--layers", type=int, default=2)
    tr.add_argument("--log-every", type=int, default=50)
    tr.add_argument("--prompt", default="the rocket ")
    tr.add_argument("--tokens", type=int, default=200)
    tr.add_argument("--temperature", type=float, default=0.8)
    tr.add_argument("--top-k", type=int, default=10)
    tr.set_defaults(fn=cmd_train)

    ge = sub.add_parser("generate", help="generate from a checkpoint")
    ge.add_argument("--ckpt", default=CKPT)
    ge.add_argument("--prompt", default="the rocket ")
    ge.add_argument("--tokens", type=int, default=200)
    ge.add_argument("--temperature", type=float, default=0.8)
    ge.add_argument("--top-k", type=int, default=10)
    ge.add_argument("--seed", type=int, default=None)
    ge.set_defaults(fn=cmd_generate)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
