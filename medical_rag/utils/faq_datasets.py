import os
from pathlib import Path
import pandas as pd
from datasets import load_dataset

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")

MAX_DOCS = int(os.getenv("MAX_DOCS", "2000"))  # increased for comprehensive coverage
INCLUDE_BOOSTER = os.getenv("INCLUDE_BOOSTER", "1") == "1"  # enable by default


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
    """Load comprehensive local datasets including our enhanced medical dataset"""
    all_dfs = []
    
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
                
                # Check if it's our comprehensive medical dataset format
                if all(col in df.columns for col in ["question", "answer", "source", "category"]):
                    # Already in correct format
                    df = df[["question", "answer", "source"]].copy()
                else:
                    # Try to find question/answer columns
                    q_col = next((c for c in df.columns if c.lower().startswith("question")), None)
                    a_col = next((c for c in df.columns if c.lower().startswith("answer")), None)
                    if not q_col or not a_col:
                        continue
                    df = df[[q_col, a_col]].rename(columns={q_col: "question", a_col: "answer"})
                    df["source"] = p.name
                
                df = df.dropna().drop_duplicates()
                df["id"] = df.index.astype(str)
                all_dfs.append(df)
                
            except Exception as e:
                print(f"Error loading {p}: {e}")
                continue
    
    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
        if len(combined_df) > MAX_DOCS:
            combined_df = combined_df.sample(MAX_DOCS, random_state=42).reset_index(drop=True)
        return combined_df
    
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
    all_boosters = []
    import json
    
    # Load original booster if exists
    booster_path = Path("data/booster/faq_booster.jsonl")
    if booster_path.exists():
        rows = []
        with booster_path.open() as f:
            for line in f:
                try:
                    obj = json.loads(line.strip())
                    q = str(obj.get("question", "")).strip()
                    a = str(obj.get("answer", "")).strip()
                    if q and a:
                        rows.append({
                            "question": q,
                            "answer": a,
                            "source": obj.get("source", "booster"),
                        })
                except Exception:
                    pass
        if rows:
            all_boosters.append(pd.DataFrame(rows))
    
    # Load comprehensive booster
    comp_booster_path = Path("data/booster/comprehensive_booster.jsonl")
    if comp_booster_path.exists():
        try:
            comp_df = pd.read_json(comp_booster_path, lines=True)
            if "question" in comp_df.columns and "answer" in comp_df.columns:
                comp_df = comp_df[["question", "answer"]].copy()
                comp_df["source"] = "comprehensive_booster"
                all_boosters.append(comp_df)
        except Exception as e:
            print(f"Error loading comprehensive booster: {e}")
    
    if all_boosters:
        combined = pd.concat(all_boosters, ignore_index=True)
        combined = combined.dropna().drop_duplicates()
        combined["id"] = (1000000 + combined.reset_index().index).astype(str)
        return combined
    
    return pd.DataFrame()
