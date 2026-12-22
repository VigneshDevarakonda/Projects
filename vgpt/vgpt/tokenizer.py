"""Character-level tokenizer: every distinct character is one token."""


class CharTokenizer:
    def __init__(self, text):
        chars = sorted(set(text))
        self.itos = {i: c for i, c in enumerate(chars)}
        self.stoi = {c: i for i, c in self.itos.items()}

    @classmethod
    def from_vocab(cls, chars):
        tok = cls.__new__(cls)
        tok.itos = {i: c for i, c in enumerate(chars)}
        tok.stoi = {c: i for i, c in tok.itos.items()}
        return tok

    @property
    def vocab_size(self):
        return len(self.itos)

    @property
    def vocab(self):
        return [self.itos[i] for i in range(self.vocab_size)]

    def encode(self, text):
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)
