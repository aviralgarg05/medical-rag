"""High-level Medical RAG Orchestrator combining query analysis, hybrid retrieval, safety, and answer generation."""
from __future__ import annotations
from typing import List, Dict, Any
from dataclasses import dataclass
import json
from pathlib import Path

from src.rag_engine import RAGEngine  # reuse existing vector setup
from src.architecture.query_classifier import classify_and_expand
from src.architecture.safety import detect_safety, apply_safety, scrub_pii
from src.architecture.retrievers import BM25Retriever, fuzzy_score
from sentence_transformers import CrossEncoder

from src.config import settings

@dataclass
class OrchestratorResult:
    answer: str
    citations: List[Dict[str, Any]]
    safety: Dict[str, Any]
    debug: Dict[str, Any]


class MedicalRAGOrchestrator:
    def __init__(self):
        self.engine = RAGEngine()
        self._bm25_ready = False
        self._bm25 = None
        self._raw_texts: List[str] = []
        self._sources: List[str] = []
        self._cross: CrossEncoder | None = None
        if settings.enable_cross_encoder == "1":
            try:
                self._cross = CrossEncoder(settings.cross_encoder_model, trust_remote_code=True)
            except Exception:
                self._cross = None

    def _ensure_bm25(self):
        if self._bm25_ready:
            return
        proc_path = Path("data/processed/faq.jsonl")
        if not proc_path.exists():
            self._bm25_ready = True
            return
        cache_path = Path(settings.bm25_cache_path)
        texts: List[str] = []
        sources: List[str] = []
        loaded = False
        if cache_path.exists():
            try:
                import pickle
                with cache_path.open("rb") as cf:
                    data = pickle.load(cf)
                texts = data.get("texts", [])
                sources = data.get("sources", [])
                loaded = True
            except Exception:
                loaded = False
        if not loaded:
            with proc_path.open() as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    q = obj.get("question", "")
                    a = obj.get("answer", "")
                    txt = f"Q: {q}\nA: {a}".strip()
                    texts.append(txt)
                    sources.append(obj.get("source", ""))
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                import pickle
                with cache_path.open("wb") as cf:
                    pickle.dump({"texts": texts, "sources": sources}, cf)
            except Exception:
                pass
        if texts:
            self._bm25 = BM25Retriever(texts)
            self._raw_texts = texts
            self._sources = sources
        self._bm25_ready = True

    def _build_scored_context(self, question: str, dense_chunks: List[str], dense_sources: List[str]):
        self._ensure_bm25()
        bm25_scores: List[tuple[int, float]] = []
        if self._bm25:
            idxs = self._bm25.retrieve(question, k=max(20, settings.top_k * 4))
            bm25_scores = [(i, 1.0 - (rank / (len(idxs) + 5))) for rank, i in enumerate(idxs)]
        fuzzy_scores: List[tuple[int, float]] = []
        if self._raw_texts:
            sample = self._raw_texts[:500]
            for i, txt in enumerate(sample):
                fs = fuzzy_score(question, txt)
                if fs > 0.65:
                    fuzzy_scores.append((i, fs * 0.6))
        scored_map: Dict[str, Dict[str, Any]] = {}
        def add(text: str, src: str, score: float, method: str):
            key = text[:180]
            item = scored_map.setdefault(key, {"text": text, "source": src, "score": 0.0, "methods": set()})
            item["score"] += score
            item["methods"].add(method)
        for t, s in zip(dense_chunks, dense_sources):
            add(t, s, settings.fusion_dense_weight, "dense")
        for i, sc in bm25_scores:
            if 0 <= i < len(self._raw_texts):
                add(self._raw_texts[i], self._sources[i], sc * settings.fusion_bm25_weight, "bm25")
        for i, sc in fuzzy_scores:
            if 0 <= i < len(self._raw_texts):
                add(self._raw_texts[i], self._sources[i], sc * settings.fusion_fuzzy_weight, "fuzzy")
        merged = list(scored_map.values())
        merged.sort(key=lambda x: x["score"], reverse=True)
        return merged

    def answer(self, question: str) -> OrchestratorResult:
        safety = detect_safety(question)
        qa = classify_and_expand(question)
        expanded_q = question
        if qa.expansions:
            expanded_q += "\nHints: " + "; ".join(qa.expansions)
        dense_res = self.engine.query(expanded_q, top_k=settings.top_k)
        dense_chunks = dense_res["retrieved"]
        dense_sources = dense_res["sources"]
        merged = self._build_scored_context(question, dense_chunks, dense_sources)
        context_blocks = [m["text"] for m in merged[: settings.top_k * 2]]  # more for reranker
        # Optional cross-encoder reranking
        if self._cross and context_blocks:
            pairs = [(question, cb) for cb in context_blocks[: settings.cross_encoder_max]]
            try:
                ce_scores = self._cross.predict(pairs)
                # Reweight top contexts
                for i, sc in enumerate(ce_scores):
                    for m in merged:
                        if m["text"].startswith(context_blocks[i][:50]):
                            m["score"] += float(sc) * settings.cross_encoder_weight
                merged.sort(key=lambda x: x["score"], reverse=True)
            except Exception:
                pass
        context_blocks = [m["text"] for m in merged[: settings.top_k]]
        base_prompt = (
            "You are a cautious, evidence-focused medical information assistant. "
            "Answer only using the provided context. Do NOT fabricate or infer beyond context. "
            "If context is insufficient, state uncertainty.\n\n" +
            f"Question: {question}\n\nContext:\n" + "\n---\n".join(context_blocks) + "\n\nAnswer:"
        )
        raw_answer = self.engine.llm.complete(base_prompt).text
        final_answer = apply_safety(raw_answer, safety)
        citations = []
        for m in merged[: settings.top_k]:
            citations.append({
                "source": m["source"],
                "score": round(m["score"], 4),
                "methods": sorted(m["methods"]),
                "snippet": m["text"][:400],
            })
        return OrchestratorResult(
            answer=scrub_pii(final_answer),
            citations=citations,
            safety={
                "level": safety.level,
                "flags": safety.flags,
                "red_flags": safety.red_flags,
                "blocked": safety.blocked,
            },
            debug={
                "intents": qa.intents,
                "expansions": qa.expansions,
                "dense_used": len(dense_chunks),
                "merged_candidates": len(merged),
            },
        )
