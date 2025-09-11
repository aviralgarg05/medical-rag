import pandas as pd
from src.faq_datasets import ensure_dirs, try_load_hf_medquad, try_load_local_raw, save_processed, try_load_booster, INCLUDE_BOOSTER
from src.rag_engine import RAGEngine


def main():
    ensure_dirs()
    df = try_load_hf_medquad()
    if df.empty:
        df = try_load_local_raw()
    if df.empty:
        raise SystemExit(
            "No dataset found. Place a CSV/JSON with columns question/answer in data/raw/ and rerun."
        )
    if INCLUDE_BOOSTER:
        bdf = try_load_booster()
        if not bdf.empty:
            df = pd.concat([df, bdf], ignore_index=True).drop_duplicates()
    out_path = save_processed(df)
    items = []
    with open(out_path) as f:
        for line in f:
            import json
            items.append(json.loads(line))

    engine = RAGEngine()
    # Reset collection to avoid mixing with previous content
    engine.reset_index()
    engine.build_or_load(items)
    print(f"Indexed {len(items)} items into Chroma at {engine.persist_dir}")


if __name__ == "__main__":
    main()
