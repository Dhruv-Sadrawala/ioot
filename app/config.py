from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://ioot:ioot@localhost:5432/ioot"
    gemini_api_key: str = ""
    groq_api_key: str = ""
    cf_account_id: str = ""
    cf_api_token: str = ""

    # Change models in one place.
    # Chat: Gemini first, Groq when Gemini is rate-limited (see app/llm.py).
    chat_model: str = "gemini-3.1-flash-lite"
    groq_model: str = "openai/gpt-oss-120b"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    groq_base_url: str = "https://api.groq.com/openai/v1"

    # Embeddings: Cloudflare Workers AI only (see app/embeddings.py).
    # Never mix models in one index; changing this means re-embedding every job.
    embedding_model: str = "@cf/baai/bge-m3"
    embedding_dim: int = 1024


settings = Settings()
