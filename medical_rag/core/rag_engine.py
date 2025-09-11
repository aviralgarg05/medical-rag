from typing import List, Dict, Optional, Any
from pathlib import Path
import re
import time

from medical_rag.config import settings


def _sanitize(name: str) -> str:
    return re.sub(r"\W+", "_", name)


class RAGEngine:
    def __init__(self, persist_dir: str | Path | None = None):
        self.persist_dir = str(persist_dir or settings.chroma_dir)
        
        # Lazy loading - initialize these when needed
        self._llm: Optional[Any] = None
        self._embed_model: Optional[Any] = None
        self._splitter: Optional[Any] = None
        self._client: Optional[Any] = None
        self._collection: Optional[Any] = None
        self._storage_context: Optional[Any] = None
        self._index: Optional[Any] = None
        
        self.collection_name = f"medical_faqs__{_sanitize(settings.gemini_embed_model)}"
    
    @property
    def llm(self):
        """Lazy load the LLM."""
        if self._llm is None:
            from llama_index.llms.gemini import Gemini
            self._llm = Gemini(model=settings.gemini_model, api_key=settings.gemini_api_key)
            # Set global LLM
            from llama_index.core import Settings
            Settings.llm = self._llm
        return self._llm
    
    @property
    def embed_model(self):
        """Lazy load the embedding model."""
        if self._embed_model is None:
            from llama_index.embeddings.gemini import GeminiEmbedding
            self._embed_model = GeminiEmbedding(
                model_name=settings.gemini_embed_model,
                api_key=settings.gemini_api_key,
            )
            # Set global embedding model
            from llama_index.core import Settings
            Settings.embed_model = self._embed_model
        return self._embed_model
    
    def warmup_embedding_model(self):
        """Warm up the embedding model with a dummy query."""
        try:
            print("Warming up embedding model...")
            start_time = time.time()
            # Trigger model loading with a simple query
            _ = self.embed_model.get_text_embedding("test medical query")
            warmup_time = time.time() - start_time
            print(f"Embedding model warmed up in {warmup_time:.3f}s")
        except Exception as e:
            print(f"Warning: Could not warm up embedding model: {e}")
    
    @property
    def splitter(self):
        """Lazy load the text splitter."""
        if self._splitter is None:
            from llama_index.core.node_parser import SentenceSplitter
            self._splitter = SentenceSplitter(chunk_size=500, chunk_overlap=80)
        return self._splitter
    
    @property
    def client(self):
        """Lazy load ChromaDB client."""
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=self.persist_dir)
        return self._client
    
    @property
    def collection(self):
        """Lazy load ChromaDB collection."""
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(name=self.collection_name)
        return self._collection
    
    @property
    def storage_context(self):
        """Lazy load storage context."""
        if self._storage_context is None:
            from llama_index.vector_stores.chroma import ChromaVectorStore
            from llama_index.core import StorageContext
            vector_store = ChromaVectorStore(chroma_collection=self.collection)
            self._storage_context = StorageContext.from_defaults(vector_store=vector_store)
        return self._storage_context
    
    @property
    def index(self):
        """Lazy load the vector index."""
        if self._index is None:
            from llama_index.core import VectorStoreIndex
            # Trigger lazy loading of embed_model first
            _ = self.embed_model
            self._index = VectorStoreIndex.from_vector_store(
                self.storage_context.vector_store, 
                storage_context=self.storage_context
            )
        return self._index

    def reset_index(self):
        """Clear the vector store and reset index."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self._collection = None
        self._storage_context = None
        self._index = None

    def build_or_load(self, items: List[Dict[str, str]]):
        """Build the index from items or load existing."""
        from llama_index.core import Document
        
        docs = []
        for item in items:
            doc = Document(
                text=item["text"],
                metadata={"source": item.get("source", "unknown")}
            )
            docs.append(doc)

        # Process documents with lazy-loaded splitter
        nodes = self.splitter.get_nodes_from_documents(docs)
        
        # Create index with lazy-loaded components
        from llama_index.core import VectorStoreIndex
        self._index = VectorStoreIndex(
            nodes, 
            storage_context=self.storage_context
        )

    def retrieve(self, query: str, top_k: int = 4):
        """Retrieve relevant documents for a query."""
        retriever = self.index.as_retriever(similarity_top_k=top_k)
        return retriever.retrieve(query)

    def query(self, query: str, top_k: int = 4) -> str:
        """Query the index and return a generated response."""
        query_engine = self.index.as_query_engine(similarity_top_k=top_k)
        response = query_engine.query(query)
        return str(response)