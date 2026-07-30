from pydantic import AliasChoices, ConfigDict, Field
from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # LLM settings
    llm_model: str = "mistral"
    ollama_base_url: str = "http://localhost:11434"
    ollama_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("OLLAMA_API_KEY", "OLLAMA_TOKEN", "OLLAMA_ACCESS_TOKEN"),
    )
    ollama_timeout: int = 30
    llm_temperature: float = 0.7
    llm_max_tokens: int = 512

    # Embedding settings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_local_files_only: bool = True
    hf_token: Optional[str] = None
    chunk_size: int = 512
    chunk_overlap: int = 100
    embedding_batch_size: int = 32

    # Database settings
    db_path: str = "src/data/hr.db"
    db_connection_timeout: int = 30
    sql_max_rows: int = 100
    sql_max_retries: int = 2

    # ChromaDB settings
    chromadb_host: str = "localhost"
    chromadb_port: int = 8000
    chromadb_collection: str = "hr_policies"
    chromadb_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("CHROMADB_API_KEY", "CHROMA_API_KEY"),
    )
    # Optional cloud config (read from env when using Chroma Cloud)
    chromadb_cloud_tenant: Optional[str] = None
    chromadb_cloud_database: Optional[str] = None

    # RAG settings
    rag_top_k: int = 5
    rag_re_rank_threshold: float = 0.5
    app_log_level: str = "INFO"

    model_config = ConfigDict(env_file=".env", extra="allow")

# Singleton instance
settings = Settings()
