from pydantic import BaseModel, ConfigDict, Field


class Budgets(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_tool_calls: int = 5
    max_llm_calls: int = Field(gt=0)
    max_tokens: int = Field(gt=0)
    max_seconds: float = Field(gt=0)
