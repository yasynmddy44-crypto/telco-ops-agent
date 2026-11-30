from typing import Literal

from pydantic import BaseModel, Field

ActionStatus = Literal["EXECUTED", "PENDING_APPROVAL", "APPROVED", "REJECTED", "DENIED"]
ActionType = Literal[
    "REFUND_DUPLICATE_CHARGE",
    "APPLY_RETENTION_PROMO",
    "REVERSE_ACCIDENTAL_ROAMING",
]


class CustomerAccount(BaseModel):
    customer_id: str
    full_name: str
    plan_code: str
    monthly_fee: float
    tenure_months: int
    churn_probability: float
    duplicate_charge_amount: float = 0.0
    accidental_roaming_charge: float = 0.0
    active_promos: list[str] = Field(default_factory=list)
    credit_balance: float = 0.0


class ActionRecord(BaseModel):
    action_id: str
    customer_id: str
    action_type: ActionType
    policy_id: str
    status: ActionStatus
    requires_human_approval: bool
    reason: str
    amount: float = 0.0
    promo_code: str | None = None
    reviewer_note: str | None = None
