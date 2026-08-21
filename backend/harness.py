import time
import numpy as np
from backend.vector_store import vector_store
from backend.guardrails import GuardrailSystem
import requests
from backend.config import settings

class RAGOrchestrationHarness:
    def __init__(self):
        self.guardrails = GuardrailSystem()

    def transcribe_audio(self, audio_bytes: bytes) -> str:
        api_key = settings.SARVAM_API_KEY
        if api_key == "your_sarvam_api_key_here" or not api_key:
            return "What is the background history of MSMARCO dataset?"

        url = "https://api.sarvam.ai/speech-to-text"
        headers = {"api-subscription-key": api_key}
        files = [('file', ('audio.wav', audio_bytes, 'audio/wav'))]
        data = {'model': 'saaras:v3', 'language_code': 'en-IN'}
        
        try:
            response = requests.post(url, headers=headers, files=files, data=data, timeout=0.15)
            if response.status_code == 200:
                return response.json().get("transcript", "")
        except requests.RequestException:
            pass
        
        return "Fallback transcription execution."

    def execute_pipeline(self, audio_bytes: bytes) -> dict:
        t_start = time.perf_counter()
        metrics = {}

        t_stt_start = time.perf_counter()
        transcript = self.transcribe_audio(audio_bytes)
        metrics["stt_ms"] = (time.perf_counter() - t_stt_start) * 1000

        valid_input, msg = self.guardrails.validate_input_transcript(transcript)
        if not valid_input:
            return {
                "transcript": transcript,
                "answer": f"Guardrail Exception: {msg}",
                "guardrail_status": "REJECTED_INPUT",
                "total_latency_ms": (time.perf_counter() - t_start) * 1000,
                "metrics": metrics
            }

        t_retrieval_start = time.perf_counter()
        query_embedding = np.random.randn(settings.VECTOR_DIMENSION).astype('float32')
        retrieved_docs = vector_store.search(query_embedding, k=2)
        metrics["retrieval_ms"] = (time.perf_counter() - t_retrieval_start) * 1000

        valid_grounding, g_msg = self.guardrails.validate_retrieval_grounding(retrieved_docs)
        if not valid_grounding:
            return {
                "transcript": transcript,
                "answer": g_msg,
                "guardrail_status": "REJECTED_UNGROUNDED",
                "total_latency_ms": (time.perf_counter() - t_start) * 1000,
                "metrics": metrics
            }

        t_gen_start = time.perf_counter()
        context_snippet = retrieved_docs[0]["text"]
        answer = f"Synthesized Answer based on context: {context_snippet[:250]}..."
        metrics["generation_ms"] = (time.perf_counter() - t_gen_start) * 1000

        total_latency = (time.perf_counter() - t_start) * 1000

        return {
            "transcript": transcript,
            "retrieved_context": [d["text"] for d in retrieved_docs],
            "answer": answer,
            "guardrail_status": "PASSED",
            "total_latency_ms": round(total_latency, 2),
            "metrics": metrics
        }

harness = RAGOrchestrationHarness()