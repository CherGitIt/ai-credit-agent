# Pydantic models the model is forced to fill in via with_structured_output /
# LangGraph's response_format, instead of us parsing "Decision: ...\n
# Confidence: ...\nReason: ..." text by eye. Shared by build_prompt.py
# (single-order chain) and agent_decide.py (agent loop, single or multi-order).

from typing import Literal, Optional

from pydantic import BaseModel, Field


class CreditDecision(BaseModel):
    """A single RELEASE/HOLD decision for one blocked order."""

    order_id: Optional[str] = Field(
        default=None, description="The order this decision is for, if known."
    )
    decision: Literal["RELEASE", "HOLD"]
    confidence: Literal["High", "Medium", "Low"]
    reason: str = Field(description="One or two sentence justification.")


class CreditDecisions(BaseModel):
    """One decision per blocked order. Empty list if the customer has none
    on hold — mirrors blocked_orders_for's 'never null' contract."""

    decisions: list[CreditDecision] = Field(default_factory=list)