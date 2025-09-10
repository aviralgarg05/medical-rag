from typing import List, Dict
from pathlib import Path
import re

from llama_index.core import Document, VectorStoreIndex, StorageContext, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.llms.gemini import Gemini
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

from src.config import settings


def _sanitize(name: str) -> str:
    return re.sub(r"\W+", "_", name)


class RAGEngine:
    def __init__(self, persist_dir: str | Path | None = None):
        self.persist_dir = str(persist_dir or settings.chroma_dir)

        # LLM and Embeddings
        self.llm = Gemini(model=settings.gemini_model, api_key=settings.gemini_api_key)
        self.embed_model = GeminiEmbedding(
            model_name=settings.gemini_embed_model,
            api_key=settings.gemini_api_key,
        )
        Settings.llm = self.llm
        Settings.embed_model = self.embed_model
        # Slightly smaller chunks to capture symptom lists better
        self.splitter = SentenceSplitter(chunk_size=500, chunk_overlap=80)

        # Vector store client
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection_name = f"medical_faqs__{_sanitize(settings.gemini_embed_model)}"
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
        vector_store = ChromaVectorStore(chroma_collection=self.collection)

        self.storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self.index = None

    def reset_index(self):
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
        vector_store = ChromaVectorStore(chroma_collection=self.collection)
        self.storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self.index = None

    def build_or_load(self, items: List[Dict]):
        if not items:
            raise ValueError("No items to index.")
        docs = []
        for it in items:
            question = it.get("question", "").strip()
            answer = it.get("answer", "").strip()
            source = it.get("source", "")
            did = it.get("id", "")
            if not question or not answer:
                continue
            # Combined, question-only, and answer-only to improve term match
            docs.append(Document(text=f"Q: {question}\nA: {answer}", metadata={"source": source, "id": did}))
            docs.append(Document(text=f"Q: {question}", metadata={"source": source, "id": f"{did}#q"}))
            docs.append(Document(text=f"A: {answer}", metadata={"source": source, "id": f"{did}#a"}))
        nodes = self.splitter.get_nodes_from_documents(docs)
        # Create an index backed by the existing vector store and upsert nodes
        self.index = VectorStoreIndex.from_vector_store(
            vector_store=self.storage_context.vector_store,
            storage_context=self.storage_context,
        )
        self.index.insert_nodes(nodes)

    def _expand_query(self, q: str) -> str:
        # Lightweight expansion for common intents
        expansions = []
        qlow = q.lower()
        if any(k in qlow for k in ["symptom", "sign", "early sign", "warning"]):
            expansions.append("symptoms signs early warning common typical")
        if any(k in qlow for k in ["cold", "flu", "influenza", "fever", "cough"]):
            expansions.append("cold flu influenza fever cough runny nose sore throat congestion")
        if "diabetes" in qlow:
            expansions.append("diabetes high blood sugar hyperglycemia type 1 type 2 frequent urination thirst fatigue blurry vision weight loss")
        if expansions:
            return q + "\nQuery hints: " + "; ".join(expansions)
        return q

    def _bm25_fallback(self, q: str, limit: int = 50) -> List[Dict]:
        # Simple keyword scan over stored nodes' texts via retriever (broad top_k, then re-rank by keyword hit count)
        broad_k = max(limit, settings.top_k * 10)
        base_retriever = self.index.as_retriever(similarity_top_k=broad_k)
        nodes = base_retriever.retrieve(q)
        terms = [t for t in re.findall(r"\w+", q.lower()) if len(t) > 2]

        def score(txt: str) -> int:
            ltxt = txt.lower()
            return sum(ltxt.count(t) for t in terms)

        ranked = sorted(nodes, key=lambda n: score(n.get_text()), reverse=True)
        return ranked[: settings.top_k]

    def _keyword_candidates_all(self, q: str, top_n: int = 40) -> List[Dict]:
        # Naive scan over processed JSONL to ensure recall even if vectors miss
        from pathlib import Path
        import json
        path = Path("data/processed/faq.jsonl")
        if not path.exists():
            return []
        terms = [t for t in re.findall(r"\w+", q.lower()) if len(t) > 2]
        scored = []
        with path.open() as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                qv = str(obj.get("question", ""))
                av = str(obj.get("answer", ""))
                src = str(obj.get("source", ""))
                text = f"Q: {qv}\nA: {av}"
                lt = text.lower()
                s = sum(lt.count(t) for t in terms)
                if s > 0:
                    scored.append((s, text, src))
        scored.sort(key=lambda x: x[0], reverse=True)
        out = []
        for _, txt, src in scored[:top_n]:
            # emulate a node-like dict with get_text and metadata
            out.append(type("_N", (), {"get_text": lambda self, t=txt: t, "metadata": {"source": src}})())
        return out

    def query(self, question: str, top_k: int | None = None) -> Dict:
        if self.index is None:
            # lazy load an existing index if present
            self.index = VectorStoreIndex.from_vector_store(
                vector_store=self.storage_context.vector_store,
                storage_context=self.storage_context,
            )
        k = top_k or settings.top_k

        # Query expansion + retrieve (wider top_k to improve recall)
        qx = self._expand_query(question)
        retriever = self.index.as_retriever(similarity_top_k=max(k * 3, 12))
        vec_nodes = retriever.retrieve(qx)

        # If weak signal, try BM25-ish fallback re-rank
        bm_nodes = []
        if len(vec_nodes) < k or (vec_nodes and getattr(vec_nodes[0], "score", None) is not None and vec_nodes[0].score < 0.3):
            bm_nodes = self._bm25_fallback(question, limit=max(40, k * 8))
        kw_nodes = self._keyword_candidates_all(question, top_n=max(40, k * 8))

        # Reciprocal Rank Fusion across sources
        fused = []
        rank_map = {}
        def add_rank(nodes_list, weight=1.0):
            for r, n in enumerate(nodes_list, start=1):
                key = n.get_text()[:200]  # heuristic key
                rank_map.setdefault(key, {"node": n, "score": 0.0})
                rank_map[key]["score"] += weight * (1.0 / (r + 60.0))
        add_rank(vec_nodes, weight=1.0)
        add_rank(bm_nodes, weight=0.8)
        add_rank(kw_nodes, weight=0.7)
        fused = sorted(rank_map.values(), key=lambda x: x["score"], reverse=True)
        nodes = [x["node"] for x in fused[:k]] or vec_nodes[:k]
        context_texts = [n.get_text() for n in nodes]
        sources = [n.metadata.get("source", "") for n in nodes]

        prompt = (
            "You are a helpful medical information assistant. Answer based only on the provided context.\n"
            "If the answer is unclear or potentially harmful, say you are not sure and recommend consulting a clinician.\n"
            "Add a brief medical disclaimer at the end.\n\n"
            f"Question: {question}\n\n"
            "Context:\n" + "\n---\n".join(context_texts) + "\n\n"
            "Answer:"
        )
        response = self.llm.complete(prompt)
        return {
            "answer": response.text,
            "sources": sources,
            "retrieved": context_texts,
        }
