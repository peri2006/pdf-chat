import os
from pydantic_settings import BaseSettings
from typing import List

class Settings(BaseSettings):
    mistral_api_key: str = os.getenv("MISTRAL_API_KEY", "")
    chroma_db_dir: str = os.getenv("CHROMA_DB_DIR", "db")
    upload_dir: str = os.getenv("UPLOAD_DIR", "uploads")
    cors_origins: List[str] = ["*"]

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()

# Ensure required directories exist
os.makedirs(settings.chroma_db_dir, exist_ok=True)
os.makedirs(settings.upload_dir, exist_ok=True)
