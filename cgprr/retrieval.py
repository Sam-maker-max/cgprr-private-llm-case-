"""Hybrid retrieval: BM25 + dense vectors, fused with Reciprocal Rank Fusion, behind hard metadata filters.

Dense encoder: by default a char 2-4-gram TF-IDF projected with SVD (LSA) -- runs offline on any CPU and is
robust to Roman-script spelling variation (koto/kotto). Set CGPRR_DENSE=st to use a real multilingual
sentence-transformer (paraphrase-multilingual-MiniLM-L12-v2) if it is installed and downloaded.
"""
from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .text import STOP, normalise_query, tokenize


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    meta: dict = field(default_factory=dict)


def chunk_documents(docs: list[dict]) -> list[Chunk]:
    """One chunk per table row, each carrying its header context (college, session, state) so a row is never
    read without knowing whose and which year's figure it is. Superseded documents are not indexed at all."""
    chunks: list[Chunk] = []
    for d in docs:
        if d["status"] != "active":
            continue
        base = {k: d.get(k) for k in ("doc_id", "doc_type", "authority", "college", "state", "session")}
        for i, row in enumerate(d.get("table", [])):
            text = f"{d['title']}. {row['label']}: {row['amount']}."
            chunks.append(Chunk(f"{d['doc_id']}#r{i}", d["doc_id"], text, {**base, "field": row["field"]}))
        chunks.append(Chunk(f"{d['doc_id']}#t", d["doc_id"], f"{d['title']}. {d['text']}", {**base, "field": None}))
    return chunks


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = [[t for t in tokenize(x) if t not in STOP] for x in texts]
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, self.docs)) / max(1, len(self.docs))
        df: Counter[str] = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> np.ndarray:
        q = [t for t in tokenize(query) if t not in STOP]
        out = np.zeros(len(self.docs))
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            for t in q:
                if t in tf:
                    f = tf[t]
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
        return out


class DenseEncoder:
    def __init__(self, texts: list[str]) -> None:
        self.kind = "lsa"
        if os.environ.get("CGPRR_DENSE") == "st":
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
                self.model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
                self.kind = "st"
                self.matrix = self.model.encode(texts, normalize_embeddings=True)
                return
            except Exception as exc:  # pragma: no cover - optional path
                print(f"[dense] sentence-transformers unavailable ({exc}); using LSA")
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        x = self.vec.fit_transform([normalise_query(t) for t in texts])
        self.svd = TruncatedSVD(n_components=min(96, x.shape[0] - 1, x.shape[1] - 1), random_state=0)
        self.matrix = normalize(self.svd.fit_transform(x))

    def encode(self, text: str) -> np.ndarray:
        if self.kind == "st":
            return self.model.encode([text], normalize_embeddings=True)[0]
        return normalize(self.svd.transform(self.vec.transform([text])))[0]

    def scores(self, query: str) -> np.ndarray:
        return self.matrix @ self.encode(query)


@dataclass
class Filters:
    session: str | None = None
    college: str | None = None
    state: str | None = None


class HybridRetriever:
    def __init__(self, docs: list[dict], mode: str = "hybrid", rrf_k: int = 60) -> None:
        self.chunks = chunk_documents(docs)
        texts = [c.text for c in self.chunks]
        self.bm25 = BM25(texts)
        self.dense = DenseEncoder(texts)
        self.mode, self.rrf_k = mode, rrf_k

    def _allowed(self, c: Chunk, f: Filters) -> bool:
        m = c.meta
        if f.session and m["session"] not in (f.session, None):
            return False
        if f.college:
            return m["college"] == f.college or (m["college"] is None and m["state"] == f.state)
        if f.state:
            return m["state"] == f.state
        return True

    def search(self, query: str, filters: Filters | None = None, k: int = 8,
               normalise: bool = True) -> list[tuple[Chunk, float]]:
        f = filters or Filters()
        q = normalise_query(query) if normalise else query.lower()
        idx = [i for i, c in enumerate(self.chunks) if self._allowed(c, f)]
        if not idx:
            return []
        fused: dict[int, float] = {}
        rankers: list[tuple[str, np.ndarray]] = []
        if self.mode in ("hybrid", "bm25"):
            rankers.append(("bm25", self.bm25.scores(q)))
        if self.mode in ("hybrid", "dense"):
            rankers.append(("dense", self.dense.scores(q)))
        for name, s in rankers:
            pool = [i for i in idx if s[i] > 0] if name == "bm25" else idx  # BM25 zero = no lexical evidence
            for r, i in enumerate(sorted(pool, key=lambda i: -s[i])):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + r + 1)
        best = sorted(fused, key=lambda i: -fused[i])[:k]
        return [(self.chunks[i], fused[i]) for i in best]

    @staticmethod
    def doc_ranking(hits: list[tuple[Chunk, float]]) -> list[str]:
        seen: list[str] = []
        for c, _ in hits:
            if c.doc_id not in seen:
                seen.append(c.doc_id)
        return seen
