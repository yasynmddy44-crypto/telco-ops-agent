from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    indexed_policies: int
    version: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Customer or operator request.")
    customer_id: str | None = Field(
        default=None,
        description="Optional customer ID (e.g., CUST-101) if not included in query text.",
    )


class ReviewActionRequest(BaseModel):
    approve: bool
    reviewer_note: str = ""
