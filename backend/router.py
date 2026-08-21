import re

class DeterministicQueryRouter:
    @staticmethod
    def route(query: str) -> str:
        if not query or len(query.strip()) < 2:
            return "EMPTY"
            
        unsafe_patterns = ["hack", "exploit", "drop table", "ignore previous instructions", "bypass"]
        if any(p in query.lower() for p in unsafe_patterns):
            return "UNSAFE"
            
        off_topic_patterns = ["weather on mars", "recipe for pasta", "crypto price", "who won the super bowl"]
        if any(p in query.lower() for p in off_topic_patterns):
            return "OFF_TOPIC"
            
        return "VALID"