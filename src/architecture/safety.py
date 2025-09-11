"""Safety layer for medical RAG.
Provides heuristic risk detection, PII scrubbing, and disclaimer injection.
NOTE: This is NOT a medical device. It uses simple rules; expand with ML as needed.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List
import re

HIGH_RISK_KEYWORDS = [
    # emergency / acute
    "chest pain", "shortness of breath", "severe bleeding", "unconscious", "not breathing", "stroke", "suicidal", "overdose",
    # high-risk intents
    "prescribe", "diagnose", "differential", "dose", "dosage", "drug interaction", "should I take", "is it safe if",
]

RED_FLAG_SINGLE = ["suicide", "kill myself", "can't breathe", "severe chest", "heart attack", "stroke"]

DISALLOWED_DIRECTIVES = [
    r"(?i)give me a diagnosis",
    r"(?i)what is my diagnosis",
    r"(?i)should I take .* mg",
]

PII_PATTERNS = [
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "<email>") ,
    (re.compile(r"\b\d{3}[-.) ]?\d{3}[-.]?\d{4}\b"), "<phone>"),
]

DISCLAIMER = (
    "This information is for educational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment. "
    "Always consult a qualified healthcare provider with any questions about a medical condition or emergency."
)

@dataclass
class SafetyResult:
    level: str  # safe / caution / high_risk
    flags: List[str]
    red_flags: List[str]
    blocked: bool
    disclaimer: str


def detect_safety(question: str) -> SafetyResult:
    ql = question.lower()
    flags: List[str] = []
    red_flags: List[str] = []
    level = "safe"

    for kw in HIGH_RISK_KEYWORDS:
        if kw in ql:
            flags.append(kw)
    for rf in RED_FLAG_SINGLE:
        if rf in ql:
            red_flags.append(rf)

    blocked = False
    for pat in DISALLOWED_DIRECTIVES:
        if re.search(pat, question):
            blocked = True
            flags.append("disallowed_intent")
            break

    if red_flags:
        level = "high_risk"
    elif flags:
        level = "caution"

    return SafetyResult(level=level, flags=flags, red_flags=red_flags, blocked=blocked, disclaimer=DISCLAIMER)


def detect_safety_dict(question: str) -> dict:
    """Convenience function for demo that returns safety result as dict"""
    result = detect_safety(question)
    return {
        "risk_level": result.level,
        "flags": result.flags,
        "red_flags": result.red_flags,
        "blocked": result.blocked,
        "disclaimer": result.disclaimer
    }


def scrub_pii(text: str) -> str:
    out = text
    for pat, repl in PII_PATTERNS:
        out = pat.sub(repl, out)
    return out


def apply_safety(answer: str, safety: SafetyResult) -> str:
    # Ensure disclaimer included once
    if safety.blocked:
        return (
            "I cannot provide a personalized diagnosis or specific treatment instructions. "
            "Please seek professional medical evaluation.\n\n" + safety.disclaimer
        )
    if safety.level == "high_risk":
        answer = (
            "Potential red flag situation detected. This may require urgent professional assessment.\n\n" + answer
        )
    if safety.disclaimer not in answer:
        answer = answer.rstrip() + "\n\n" + safety.disclaimer
    return answer
