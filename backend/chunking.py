def advanced_metadata_chunking(dataset_subset):
    """
    Transforms MSMARCO-XI raw rows into metadata-aware rich context blocks.
    Preserves passage boundaries and prepends contextual tracking metadata.
    """
    structured_chunks = []
    
    for idx, item in enumerate(dataset_subset):
        query_id = item.get("query_id", idx)
        passages = item.get("passages", {}).get("Translated_passages", [])
        selected_flags = item.get("passages", {}).get("is_selected", [])
        
        for p_idx, passage in enumerate(passages):
            if not passage or not passage.strip():
                continue
                
            is_gold = selected_flags[p_idx] if p_idx < len(selected_flags) else 0
            
            chunk_text = (
                f"[Source: MSMARCO-XI] [QID: {query_id}] "
                f"[PassageIndex: {p_idx}] [GoldRelevance: {is_gold}] "
                f"Context Content: {passage.strip()}"
            )
            structured_chunks.append({
                "chunk_id": f"q_{query_id}_p_{p_idx}",
                "text": chunk_text,
                "metadata": {"query_id": query_id, "is_gold": is_gold}
            })
            
    return structured_chunks