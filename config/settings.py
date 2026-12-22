from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str
    pinecone_api_key: str
    pinecone_index: str
    redis_url: str
    tavily_api_key: str
