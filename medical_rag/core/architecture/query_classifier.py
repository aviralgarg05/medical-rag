"""Lightweight rule-based query classifier & expander for medical intents.
Return intent labels and expansion hints.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List
import re

INTENT_PATTERNS = {
    "symptoms": [r"symptom", r"signs? of", r"early signs?", r"warning"],
    "treatment": [r"treat", r"therapy", r"manage", r"cure"],
    "drug_interaction": [r"interaction", r"mix .* with", r"take .* with"],
    "diagnosis": [r"diagnos", r"what is my", r"do I have"],
    "prevention": [r"prevent", r"avoid getting"],
    "lifestyle": [r"diet", r"exercise", r"lifestyle", r"nutrition"],
}

SYN_EXPANSIONS = {
    "diabetes": "diabetes hyperglycemia type 1 type 2 blood sugar glucose insulin",
    "hypertension": "hypertension high blood pressure bp systolic diastolic",
    "asthma": "asthma wheeze bronchospasm inhaler airway",
    "covid": "covid coronavirus sars-cov-2 infection",
}

@dataclass
class QueryAnalysis:
    intents: List[str]
    expansions: List[str]


def classify_and_expand(question: str) -> QueryAnalysis:
    ql = question.lower()
    intents: List[str] = []
    for intent, pats in INTENT_PATTERNS.items():
        for pat in pats:
            if re.search(pat, ql):
                intents.append(intent)
                break
    expansions: List[str] = []
    for key, exp in SYN_EXPANSIONS.items():
        if key in ql:
            expansions.append(exp)
    # simple heuristic: if no intent, assume general_info
    if not intents:
        intents.append("general_info")
    return QueryAnalysis(intents=intents, expansions=expansions)


def classify_and_expand_dict(question: str) -> dict:
    """Convenience function for demo that returns query analysis as dict"""
    result = classify_and_expand(question)
    expanded_query = question
    if result.expansions:
        expanded_query = question + " " + " ".join(result.expansions)
    
    return {
        "intent": result.intents[0] if result.intents else "general_info",
        "all_intents": result.intents,
        "expanded_query": expanded_query,
        "expansions": result.expansions
    }
