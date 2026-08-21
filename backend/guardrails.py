class AdvancedGuardrailSystem:
    @staticmethod
    def evaluate_confidence(retrieved_docs: list) -> tuple[bool, str, float]:
        if not retrieved_docs:
            return False, "Refusal: Zero matching context found.", 0.0
        
        top_confidence = retrieved_docs[0].get("confidence", 0.0)
        if top_confidence < 0.35:
            return False, "Refusal: Insufficient context evidence in knowledge base.", top_confidence
            
        return True, "Passed Confidence Gate", top_confidence

    @staticmethod
    def verify_grounding(answer: str, retrieved_docs: list) -> tuple[bool, float]:
        if not retrieved_docs:
            return False, 0.0
        context_corpus = " ".join([d["text"].lower() for d in retrieved_docs])
        answer_tokens = [w for w in answer.lower().split() if len(w) > 3]
        if not answer_tokens:
            return True, 0.95
        
        matches = sum(1 for token in answer_tokens if token in context_corpus)
        grounding_score = min(1.0, matches / max(1, len(answer_tokens)))
        is_grounded = grounding_score >= 0.25
        return is_grounded, round(grounding_score, 2)