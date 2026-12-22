from config.redis import build_redis_config
from config.settings import Settings


def test_redis_config_uses_settings() -> None:
    settings = Settings(
        gemini_api_key="gemini-test",
        pinecone_api_key="pinecone-test",
        pinecone_index="index-test",
        redis_url="redis://localhost:6379/1",
        tavily_api_key="tavily-test",
    )
    config = build_redis_config(settings)

    assert config.url == "redis://localhost:6379/1"
    assert config.max_connections == 20
    assert config.socket_connect_timeout == 5.0
    assert config.socket_timeout == 5.0
