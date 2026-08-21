import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    SARVAM_API_KEY: str = os.getenv("SARVAM_API_KEY", "your_sarvam_api_key_here")
    VECTOR_DIMENSION: int = 384
    LATENCY_TARGET_MS: float = 200.0

settings = Settings()