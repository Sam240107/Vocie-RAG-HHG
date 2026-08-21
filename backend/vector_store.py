import faiss
import numpy as np
from typing import List, Dict, Any
from backend.config import settings

class FAISSVectorStore:
    def __init__(self):
        self.dimension = settings.VECTOR_DIMENSION
        self.index = faiss.IndexFlatL2(self.dimension)
        self.documents = []

    def add_documents(self, docs: List[Dict[str, Any]], embeddings: np.ndarray):
        if len(docs) != embeddings.shape[0]:
            raise ValueError("Document count and embedding row mismatch.")
        self.documents.extend(docs)
        self.index.add(embeddings.astype('float32'))

    def search(self, query_vector: np.ndarray, k: int = 3) -> List[Dict[str, Any]]:
        if self.index.ntotal == 0:
            return []
        qv = query_vector.reshape(1, -1).astype('float32')
        distances, indices = self.index.search(qv, k)
        
        results = []
        for rank, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.documents):
                doc = self.documents[idx].copy()
                dist = float(distances[0][rank])
                # Convert L2 distance to simulated similarity score (0 to 1)
                doc["distance"] = dist
                doc["confidence"] = max(0.0, 1.0 - (dist / 10.0))
                results.append(doc)
        return results

vector_store = FAISSVectorStore()