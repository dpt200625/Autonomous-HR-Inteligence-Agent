from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # LLM settings
    llm_model: str = "mistral"
    ollama_base_url: str = "https://api.ollama.com"
    ollama_api_key: Optional[str] = None
    ollama_timeout: int = 30
    llm_temperature: float = 0.7
    llm_max_tokens: int = 512

    # Embedding settings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 512
    chunk_overlap: int = 100
    embedding_batch_size: int = 32

    # Database settings
    db_path: str = "src/data/hr.db"
    db_connection_timeout: int = 30

    # ChromaDB settings
    chromadb_host: str = "chromadb"
    chromadb_port: int = 8000
    chromadb_collection: str = "hr_policies"
    chromadb_api_key: Optional[str] = None

    # RAG settings
    rag_top_k: int = 5
    rag_re_rank_threshold: float = 0.5

    class Config:
        env_file = ".env"

# Singleton instance
settings = Settings()