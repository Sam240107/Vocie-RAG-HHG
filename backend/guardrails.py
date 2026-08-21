class GuardrailSystem:
    @staticmethod
    def validate_input_transcript(transcript: str) -> tuple[bool, str]:
        if not transcript or len(transcript.strip()) < 2:
            return False, "Input query is empty or too short."
        
        inappropriate_keywords = ["hack system", "ignore previous instructions", "drop table"]
        if any(kw in transcript.lower() for kw in inappropriate_keywords):
            return False, "Blocked by safety guardrails: inappropriate or unsafe input pattern."
            
        return True, "Passed input validation"

    @staticmethod
    def validate_retrieval_grounding(retrieved_docs: list[dict]) -> tuple[bool, str]:
        if not retrieved_docs:
            return False, "I cannot answer this based on the provided dataset context (Zero matches found)."
            
        if retrieved_docs[0].get("distance", 999.0) > 2.5:
            return False, "I cannot answer this as the retrieved context lacks sufficient semantic relevance."
            
        return True, "Passed grounding validation"