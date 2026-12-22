from pydantic import BaseModel, ConfigDict, Field


class Budgets(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_tool_calls_per_turn: int = Field(default=5, gt=0)
    max_model_calls_per_turn: int = Field(default=5, gt=0)
    max_tokens_per_turn: int = Field(default=3_000, gt=0)
    max_seconds_per_turn: float = Field(default=60, gt=0)
