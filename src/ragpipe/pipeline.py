"""A small retrieval-augmented question answering pipeline with no dependencies.

retrieve (BM25, TF-IDF cosine, or both fused) -> pick evidence -> answer with a citation, or refuse.
The default answerer is extractive (it copies a sentence from a retrieved passage), so it cannot invent text.
An LLM can be plugged in through CallableGenerator; this repo does not ship or call one.
"""
import json
import math
import re
from collections import Counter
from dataclasses import dataclass

STOP = set("""a an the is are was were be been do does did can could will would should may might to of in on at for from by with
and or but if then so as it its this that these those i you we they he she my your our their me us them what when where who whom how
which why not no yes any some there here about into than also just only very much many more most""".split())


def _stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokenize(text):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(t) for t in toks if t not in STOP]


@dataclass
class Passage:
    id: str
    title: str
    text: str


def load_passages(path):
    with open(path, encoding="utf-8") as f:
        return [Passage(**json.loads(l)) for l in f if l.strip()]


def load_questions(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class BM25:
    def __init__(self, passages, k1=1.5, b=0.75):
        self.passages, self.k1, self.b = passages, k1, b
        self.docs = [Counter(tokenize(p.title + " " + p.text)) for p in passages]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / len(self.len)
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(passages)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query):
        q = tokenize(query)
        out = []
        for d, L in zip(self.docs, self.len):
            s = 0.0
            for t in q:
                if t in d:
                    f = d[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out.append(s)
        return out

    def search(self, query, k=3):
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: (-sc[i], i))[:k]
        return [(self.passages[i], sc[i]) for i in order]


class TfidfCosine:
    def __init__(self, passages):
        self.passages = passages
        docs = [Counter(tokenize(p.title + " " + p.text)) for p in passages]
        df = Counter()
        for d in docs:
            df.update(d.keys())
        n = len(passages)
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, counts):
        v = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in counts.items() if t in self.idf}
        n = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / n for t, x in v.items()}

    def scores(self, query):
        q = self._vec(Counter(tokenize(query)))
        return [sum(x * v.get(t, 0.0) for t, x in q.items()) for v in self.vecs]

    def search(self, query, k=3):
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: (-sc[i], i))[:k]
        return [(self.passages[i], sc[i]) for i in order]


class Hybrid:
    """Reciprocal rank fusion of BM25 and TF-IDF cosine. The returned score is the BM25 score of the passage,
    so a refusal threshold stays on one interpretable scale."""

    def __init__(self, passages, rrf_k=60):
        self.passages, self.rrf_k = passages, rrf_k
        self.bm, self.tf = BM25(passages), TfidfCosine(passages)

    def search(self, query, k=3):
        a, b = self.bm.scores(query), self.tf.scores(query)
        ra = {i: r for r, i in enumerate(sorted(range(len(a)), key=lambda i: (-a[i], i)))}
        rb = {i: r for r, i in enumerate(sorted(range(len(b)), key=lambda i: (-b[i], i)))}
        fused = {i: 1 / (self.rrf_k + ra[i] + 1) + 1 / (self.rrf_k + rb[i] + 1) for i in ra}
        order = sorted(fused, key=lambda i: (-fused[i], i))[:k]
        return [(self.passages[i], a[i]) for i in order]


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


class ExtractiveAnswerer:
    """Pick the sentences from the retrieved passages that share the most weighted terms with the question."""

    def __init__(self, idf, max_sentences=2, rel_cutoff=0.6):
        self.idf, self.max_sentences, self.rel_cutoff = idf, max_sentences, rel_cutoff

    def answer(self, question, hits):
        q = set(tokenize(question))
        cands = []
        for rank, (p, _) in enumerate(hits):
            for j, s in enumerate(split_sentences(p.text)):
                st = set(tokenize(s))
                overlap = sum(self.idf.get(t, 1.0) for t in q & st)
                cands.append((overlap - 0.05 * rank, rank, j, s, p.id))
        cands.sort(key=lambda c: (-c[0], c[1], c[2]))
        top = [c for c in cands[: self.max_sentences] if c[0] > 0]
        # keep a second sentence only if it is nearly as relevant as the best one
        if len(top) > 1 and top[1][0] < self.rel_cutoff * top[0][0]:
            top = top[:1]
        return " ".join(c[3] for c in top), sorted({c[4] for c in top})


class CallableGenerator:
    """Wrap any function(question, passages) -> str, for example a call to an LLM API. Not used by default."""

    def __init__(self, fn):
        self.fn = fn

    def answer(self, question, hits):
        text = self.fn(question, [p for p, _ in hits])
        return text, [p.id for p, _ in hits]


class RagPipeline:
    def __init__(self, retriever, answerer, k=3, min_score=0.0):
        self.retriever, self.answerer, self.k, self.min_score = retriever, answerer, k, min_score

    def ask(self, question):
        hits = self.retriever.search(question, self.k)
        if not hits or hits[0][1] < self.min_score:
            return {"answer": None, "citations": [], "hits": [(p.id, s) for p, s in hits], "refused": True}
        text, cites = self.answerer.answer(question, hits)
        if not text:
            return {"answer": None, "citations": [], "hits": [(p.id, s) for p, s in hits], "refused": True}
        return {"answer": text, "citations": cites, "hits": [(p.id, s) for p, s in hits], "refused": False}
