import faiss
import numpy as np
from backend.config import settings

class FAISSVectorStore:
    def __init__(self):
        self.dimension = settings.VECTOR_DIMENSION
        self.index = faiss.IndexFlatL2(self.dimension)
        self.stored_documents = []

    def add_documents(self, documents: list[dict], embeddings: np.ndarray):
        if len(documents) != embeddings.shape[0]:
            raise ValueError("Mismatch between document count and embedding array shape.")
        self.stored_documents.extend(documents)
        self.index.add(embeddings.astype('float32'))

    def search(self, query_embedding: np.ndarray, k: int = 3) -> list[dict]:
        if self.index.ntotal == 0:
            return []
        
        query_vector = query_embedding.reshape(1, -1).astype('float32')
        distances, indices = self.index.search(query_vector, k)
        
        results = []
        for rank, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.stored_documents):
                doc = self.stored_documents[idx].copy()
                doc["distance"] = float(distances[0][rank])
                results.append(doc)
        return results

vector_store = FAISSVectorStore()