import re
from typing import List, Dict, Any

class MultiStrategyChunker:
    def __init__(self, chunk_size: int = 200, overlap: int = 40):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_passage(self, passage_text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        text = passage_text.strip()
        words = text.split()
        
        # Strategy 1: Passage Preserving (for short, concise records)
        if len(words) <= self.chunk_size:
            return [{
                "chunk_id": f"{metadata.get('query_id', 'q')}_p_{metadata.get('passage_id', 0)}_preserve",
                "text": text,
                "strategy": "PASSAGE_PRESERVING",
                "metadata": {**metadata, "position": 0}
            }]

        # Strategy 3: Boundary-Aware Sentence Splitting (high semantic coherence)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) > 1 and len(text) < self.chunk_size * 2.5:
            return [{
                "chunk_id": f"{metadata.get('query_id', 'q')}_p_{metadata.get('passage_id', 0)}_sent_{i}",
                "text": sent,
                "strategy": "BOUNDARY_AWARE",
                "metadata": {**metadata, "position": i}
            } for i, sent in enumerate(sentences) if sent.strip()]

        # Strategy 2: Overlapping Sliding Window (for dense, long passages)
        chunks = []
        step = max(1, self.chunk_size - self.overlap)
        for idx, i in enumerate(range(0, len(words), step)):
            chunk_words = words[i:i + self.chunk_size]
            chunk_text = " ".join(chunk_words)
            if not chunk_text:
                continue
            chunks.append({
                "chunk_id": f"{metadata.get('query_id', 'q')}_p_{metadata.get('passage_id', 0)}_win_{idx}",
                "text": chunk_text,
                "strategy": "SLIDING_WINDOW",
                "metadata": {**metadata, "position": idx}
            })
            if i + self.chunk_size >= len(words):
                break
                
        return chunks