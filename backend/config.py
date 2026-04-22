import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Retrieve configurations from environment variables
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    LLM_MODEL: str = "llama-3.1-8b-instant"

settings = Settings()
