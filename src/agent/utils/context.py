from pydantic import BaseModel, ConfigDict

from schemas.access import UserContext


class RunContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    user: UserContext
