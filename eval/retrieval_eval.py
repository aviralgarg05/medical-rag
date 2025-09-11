"""Simple retrieval evaluation harness.
Measures recall@k over a sample of QA pairs using dense engine + hybrid orchestrator.
"""
from __future__ import annotations
import random
import json
from pathlib import Path
from statistics import mean
from typing import List

from src.orchestrator import MedicalRAGOrchestrator
from src.rag_engine import RAGEngine

DATA_PATH = Path("data/processed/faq.jsonl")
SAMPLE = 50
K_VALUES = [1, 3, 5, 8]


def load_items() -> List[dict]:
    if not DATA_PATH.exists():
        raise SystemExit("Processed dataset not found. Run ingest first.")
    items = []
    with DATA_PATH.open() as f:
        for line in f:
            try:
                items.append(json.loads(line))
            except Exception:
                continue
    return items


def eval_engine(engine: RAGEngine, samples: List[dict]):
    results = {k: [] for k in K_VALUES}
    for ex in samples:
        q = ex["question"]
        gold = ex["answer"].lower()[:120]
        res = engine.query(q, top_k=max(K_VALUES))
        for k in K_VALUES:
            ctx = "\n".join(res["retrieved"][:k]).lower()
            hit = any(t in ctx for t in gold.split()[:6])  # token overlap proxy
            results[k].append(1 if hit else 0)
    return {k: mean(v) for k, v in results.items()}


def eval_orchestrator(orch: MedicalRAGOrchestrator, samples: List[dict]):
    results = {k: [] for k in K_VALUES}
    for ex in samples:
        q = ex["question"]
        gold = ex["answer"].lower()[:120]
        res = orch.answer(q)
        for k in K_VALUES:
            subset = "\n".join(c["snippet"].lower() for c in res.citations[:k])
            hit = any(t in subset for t in gold.split()[:6])
            results[k].append(1 if hit else 0)
    return {k: mean(v) for k, v in results.items()}


def main():
    items = load_items()
    if len(items) < SAMPLE:
        print(f"Dataset smaller than sample size ({len(items)} < {SAMPLE}); using all.")
        sample = items
    else:
        sample = random.sample(items, SAMPLE)
    engine = RAGEngine()
    orch = MedicalRAGOrchestrator()
    print("Evaluating dense engine...")
    de = eval_engine(engine, sample)
    print("Evaluating hybrid orchestrator...")
    ho = eval_orchestrator(orch, sample)
    print("Results (recall@k proxy):")
    for k in K_VALUES:
        print(f"k={k}: dense={de[k]:.3f} hybrid={ho[k]:.3f}")

if __name__ == "__main__":
    main()
