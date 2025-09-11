"""Hybrid retrieval components: dense (existing vector index), BM25, and fuzzy scoring."""
from __future__ import annotations
from typing import List, Sequence
import re
from dataclasses import dataclass

try:
    from rank_bm25 import BM25Okapi  # type: ignore
except Exception:  # pragma: no cover - dependency optional until installed
    BM25Okapi = None  # type: ignore

try:
    from rapidfuzz import fuzz  # type: ignore
except Exception:  # pragma: no cover
    fuzz = None  # type: ignore

STOPWORDS = {"the","a","an","and","or","to","of","in","for","on","with","by","is","are"}
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float
    method: str


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text) if t.lower() not in STOPWORDS]


class BM25Retriever:
    def __init__(self, corpus: Sequence[str]):
        self.corpus = list(corpus)
        self.tokenized = [_tokenize(c) for c in self.corpus]
        self._bm25 = BM25Okapi(self.tokenized) if BM25Okapi else None

    def retrieve(self, query: str, k: int = 10) -> List[int]:
        if not self._bm25:
            return []
        toks = _tokenize(query)
        scores = self._bm25.get_scores(toks)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
        return [idx for idx, _ in ranked]


def fuzzy_score(a: str, b: str) -> float:
    if not fuzz:
        return 0.0
    return float(fuzz.partial_ratio(a, b)) / 100.0
