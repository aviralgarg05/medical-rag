import os
from pathlib import Path
import pandas as pd
from datasets import load_dataset

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")

MAX_DOCS = int(os.getenv("MAX_DOCS", "800"))  # configurable cap for faster precise indexing
INCLUDE_BOOSTER = os.getenv("INCLUDE_BOOSTER", "0") == "1"


def ensure_dirs():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)


def _normalize_qa_rows(rows, qcol, acol, source_name: str) -> pd.DataFrame:
    norm = []
    for r in rows:
        qv = r[qcol]
        av = r[acol]
        # Flatten list/tuple values
        if isinstance(qv, (list, tuple)):
            qv = " ".join(map(str, qv))
        if isinstance(av, (list, tuple)):
            av = " ".join(map(str, av))
        norm.append({"question": str(qv), "answer": str(av)})
    df = pd.DataFrame(norm).dropna().drop_duplicates()
    if len(df) > MAX_DOCS:
        df = df.sample(MAX_DOCS, random_state=42).reset_index(drop=True)
    df["source"] = source_name
    df["id"] = df.index.astype(str)
    return df


def try_load_hf_medquad() -> pd.DataFrame:
    # 1) Hugging Face datasets API (preferred)
    try:
        candidates = [
            ("lavita/MedQuAD", "train"),
            ("abachaa/MedQuAD", "train"),
            ("GonzaloValdenebro/MedicalQuestionAnsweringDataset", "train"),
        ]
        for name, split in candidates:
            try:
                ds = load_dataset(name, split=split)
                cand_q = ["question", "Question", "query", "Q", "questions", "title"]
                cand_a = ["answer", "Answer", "A", "response", "answers", "text"]
                qcol = next((c for c in cand_q if c in ds.features), None)
                acol = next((c for c in cand_a if c in ds.features), None)
                if not qcol or not acol:
                    continue
                rows = list(ds)
                if not rows:
                    continue
                return _normalize_qa_rows(rows, qcol, acol, source_name=name)
            except Exception:
                continue
    except Exception:
        pass

    # 2) Static CSV URL mirrors from HF repos (with minimal retries)
    try:
        import time
        import requests
        urls = [
            "https://huggingface.co/datasets/GonzaloValdenebro/MedicalQuestionAnsweringDataset/resolve/main/MedicalQADataset.csv?download=true",
            "https://huggingface.co/datasets/GonzaloValdenebro/MedicalQuestionAnsweringDataset/resolve/main/MedicalQADataset.csv",
        ]
        for url in urls:
            for _ in range(2):
                try:
                    resp = requests.get(url, timeout=30)
                    if resp.status_code == 200 and len(resp.content) > 0:
                        tmp = RAW_DIR / "medquad.csv"
                        tmp.write_bytes(resp.content)
                        df = pd.read_csv(tmp)
                        q_col = next((c for c in df.columns if c.lower().startswith("question")), None)
                        a_col = next((c for c in df.columns if c.lower().startswith("answer")), None)
                        if not q_col or not a_col:
                            break
                        df = df[[q_col, a_col]].rename(columns={q_col: "question", a_col: "answer"})
                        df = df.dropna().drop_duplicates()
                        if len(df) > MAX_DOCS:
                            df = df.sample(MAX_DOCS, random_state=42).reset_index(drop=True)
                        df["source"] = "medquad_hf_csv"
                        df["id"] = df.index.astype(str)
                        return df
                except Exception:
                    time.sleep(1.0)
                    continue
    except Exception:
        pass
    # If nothing worked, return empty (no local sample fallback for precision)
    return pd.DataFrame()


def try_load_local_raw() -> pd.DataFrame:
    # Try common local files
    for pattern in ["*.csv", "*.json", "*.jsonl"]:
        for p in RAW_DIR.glob(pattern):
            try:
                if p.suffix.lower() == ".csv":
                    df = pd.read_csv(p)
                elif p.suffix.lower() == ".jsonl":
                    df = pd.read_json(p, lines=True)
                else:
                    df = pd.read_json(p)
                q_col = next((c for c in df.columns if c.lower().startswith("question")), None)
                a_col = next((c for c in df.columns if c.lower().startswith("answer")), None)
                if not q_col or not a_col:
                    continue
                df = df[[q_col, a_col]].rename(columns={q_col: "question", a_col: "answer"})
                df = df.dropna().drop_duplicates()
                if len(df) > MAX_DOCS:
                    df = df.sample(MAX_DOCS, random_state=42).reset_index(drop=True)
                df["source"] = p.name
                df["id"] = df.index.astype(str)
                return df
            except Exception:
                continue
    return pd.DataFrame()


def save_processed(df: pd.DataFrame) -> Path:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    out = PROC_DIR / "faq.jsonl"
    with out.open("w") as f:
        for _, row in df.iterrows():
            import json
            obj = {
                "id": str(row.get("id", "")),
                "question": str(row.get("question", "")),
                "answer": str(row.get("answer", "")),
                "source": str(row.get("source", "")),
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    return out


def try_load_booster() -> pd.DataFrame:
    """Load optional booster Q/A to improve recall for common symptom queries."""
    booster_path = Path("data/booster/faq_booster.jsonl")
    if not booster_path.exists():
        return pd.DataFrame()
    rows = []
    import json
    with booster_path.open() as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            q = str(obj.get("question", "")).strip()
            a = str(obj.get("answer", "")).strip()
            if not q or not a:
                continue
            rows.append({
                "question": q,
                "answer": a,
                "source": obj.get("source", "booster"),
            })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).dropna().drop_duplicates()
    # keep small booster as-is; add ids
    df["id"] = (1000000 + df.reset_index().index).astype(str)
    return df
