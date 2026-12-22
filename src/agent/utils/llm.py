from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from config.settings import Settings


def build_gemini_chat_model(settings: Settings, model: str) -> BaseChatModel:
    return ChatGoogleGenerativeAI(model=model, google_api_key=settings.gemini_api_key)
