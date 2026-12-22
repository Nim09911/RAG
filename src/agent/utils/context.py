from pydantic import BaseModel, ConfigDict

from schemas.auth import UserContext


class RunContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    user: UserContext
