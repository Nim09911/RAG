from pydantic import BaseModel, ConfigDict

from config.settings import Settings


class RedisConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    url: str
    max_connections: int = 20
    socket_connect_timeout: float = 5.0
    socket_timeout: float = 5.0


def build_redis_config(settings: Settings) -> RedisConfig:
    return RedisConfig(url=settings.redis_url)
