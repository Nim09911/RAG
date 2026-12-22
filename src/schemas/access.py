from enum import StrEnum

from pydantic import BaseModel


class Sensitivity(StrEnum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"


class Role(StrEnum):
    GUEST = "guest"
    EMPLOYEE = "employee"
    LEADERSHIP = "leadership"


class UserContext(BaseModel):
    model_config = {"frozen": True}

    user_id: str
    tenant_id: str
    role: Role

    @property
    def allowed_sensitivities(self) -> set[Sensitivity]:
        if self.role == Role.LEADERSHIP:
            return {Sensitivity.PUBLIC, Sensitivity.INTERNAL, Sensitivity.CONFIDENTIAL}
        if self.role == Role.EMPLOYEE:
            return {Sensitivity.PUBLIC, Sensitivity.INTERNAL}
        return {Sensitivity.PUBLIC}
