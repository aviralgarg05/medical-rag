import argparse
from src.rag_engine import RAGEngine
from src.orchestrator import MedicalRAGOrchestrator


def main():
    parser = argparse.ArgumentParser(description="Medical RAG CLI (dense or hybrid)")
    parser.add_argument("--query", type=str, help="Your question", required=False)
    parser.add_argument("--dense-only", action="store_true", help="Use legacy dense engine instead of hybrid orchestrator")
    args = parser.parse_args()

    orchestrator = MedicalRAGOrchestrator()
    engine = RAGEngine()  # for dense-only mode

    def ask(q: str):
        if args.dense_only:
            res = engine.query(q)
            answer = res["answer"]
            sources = res["sources"]
        else:
            ores = orchestrator.answer(q)
            answer = ores.answer
            sources = [c["source"] for c in ores.citations]
        print("\nAnswer:\n", answer)
        print("\nSources:")
        for s in sources:
            print("-", s)

    if args.query:
        ask(args.query)
        return

    print("Type your question (Ctrl+C to exit):")
    try:
        while True:
            q = input("> ").strip()
            if not q:
                continue
            ask(q)
            print()
    except KeyboardInterrupt:
        print("\nGoodbye")


if __name__ == "__main__":
    main()
