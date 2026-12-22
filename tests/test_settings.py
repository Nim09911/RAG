from pathlib import Path

import pytest
from pydantic import ValidationError

from config.settings import Settings


@pytest.fixture
def settings_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    values = {
        "GEMINI_API_KEY": "gemini-test",
        "PINECONE_API_KEY": "pinecone-test",
        "PINECONE_INDEX": "index-test",
        "REDIS_URL": "redis://localhost:6379/0",
        "TAVILY_API_KEY": "tavily-test",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    return values


def test_missing_required_environment_variable_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for key in (
        "GEMINI_API_KEY",
        "PINECONE_API_KEY",
        "PINECONE_INDEX",
        "REDIS_URL",
        "TAVILY_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValidationError):
        Settings()


def test_settings_load_from_environment(settings_env: dict[str, str]) -> None:
    settings = Settings()

    assert settings.gemini_api_key == settings_env["GEMINI_API_KEY"]
    assert settings.pinecone_api_key == settings_env["PINECONE_API_KEY"]
    assert settings.pinecone_index == settings_env["PINECONE_INDEX"]
    assert settings.redis_url == settings_env["REDIS_URL"]
    assert settings.tavily_api_key == settings_env["TAVILY_API_KEY"]


def test_settings_load_from_dotenv_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    values = {
        "GEMINI_API_KEY": "dotenv-gemini",
        "PINECONE_API_KEY": "dotenv-pinecone",
        "PINECONE_INDEX": "dotenv-index",
        "REDIS_URL": "redis://localhost:6379/1",
        "TAVILY_API_KEY": "dotenv-tavily",
    }
    for key in values:
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(
        "".join(f"{key}={value}\n" for key, value in values.items()), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    settings = Settings()

    assert settings.gemini_api_key == values["GEMINI_API_KEY"]
    assert settings.pinecone_api_key == values["PINECONE_API_KEY"]
    assert settings.pinecone_index == values["PINECONE_INDEX"]
    assert settings.redis_url == values["REDIS_URL"]
    assert settings.tavily_api_key == values["TAVILY_API_KEY"]


def test_tenant_is_not_a_configuration_field(
    settings_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TENANT_ID", "tenant-test")
    settings = Settings()

    assert "tenant_id" not in Settings.model_fields
    assert not hasattr(settings, "tenant_id")
