import argparse
from src.rag_engine import RAGEngine


def main():
    parser = argparse.ArgumentParser(description="Medical FAQ RAG CLI")
    parser.add_argument("--query", type=str, help="Your question", required=False)
    args = parser.parse_args()

    engine = RAGEngine()

    if args.query:
        res = engine.query(args.query)
        print("Answer:\n", res["answer"]) 
        print("\nSources:")
        for s in res["sources"]:
            print("-", s)
        return

    print("Type your question (Ctrl+C to exit):")
    try:
        while True:
            q = input("> ").strip()
            if not q:
                continue
            res = engine.query(q)
            print("\nAnswer:\n", res["answer"]) 
            print("\nSources:")
            for s in res["sources"]:
                print("-", s)
            print()
    except KeyboardInterrupt:
        print("\nGoodbye")


if __name__ == "__main__":
    main()
