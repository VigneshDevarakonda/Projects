"""Stage 3 - TF-IDF embeddings from scratch (sparse dict vectors).

    tf(t, d)  = 1 + log(count(t, d))          (sublinear: repeats matter less)
    idf(t)    = log((1 + N) / (1 + df(t))) + 1 (rare terms weigh more)
    vector    = tf * idf, L2-normalised so cosine = dot product
"""
import math, re
from collections import Counter

STOPWORDS = set("a an and are as at be by for from has have how in into is it its "
                "of on or that the their then there these they this to was what "
                "when which who will with you your".split())
_TOKEN = re.compile(r"[a-z0-9]+")

def tokenize(text):
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]

class TfidfEmbedder:
    def __init__(self):
        self.idf = {}
        self.n_docs = 0

    def fit(self, texts):
        self.n_docs = len(texts)
        df = Counter()
        for text in texts:
            df.update(set(tokenize(text)))
        self.idf = {t: math.log((1 + self.n_docs) / (1 + c)) + 1.0
                    for t, c in df.items()}
        return self

    def transform(self, text):
        """Text -> L2-normalised sparse vector {term: weight}."""
        counts = Counter(t for t in tokenize(text) if t in self.idf)
        vec = {t: (1.0 + math.log(c)) * self.idf[t] for t, c in counts.items()}
        norm = math.sqrt(sum(w * w for w in vec.values()))
        return {t: w / norm for t, w in vec.items()} if norm else {}

    def fit_transform(self, texts):
        self.fit(texts)
        return [self.transform(t) for t in texts]
