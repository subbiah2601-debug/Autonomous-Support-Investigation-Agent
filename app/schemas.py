from typing import Any, TypedDict

from pydantic import BaseModel, Field


class Classification(BaseModel):
    queue: str
    type: str
    priority: str
    tags: list[str]


class Triage(BaseModel):
    classification: Classification
    clarification_question: str = Field(description="Empty unless essential information is missing")


class Evidence(BaseModel):
    case_id: str
    summary: str = Field(min_length=1)


class Escalation(BaseModel):
    required: bool
    reason: str


class Result(BaseModel):
    case_id: str
    analysis: str = Field(min_length=1)
    resolution: str = Field(min_length=1)
    evidence: list[Evidence]
    confidence: float = Field(ge=0, le=1)
    classification: Classification
    escalation: Escalation


class Grounding(BaseModel):
    passed: bool
    reason: str


class Input(TypedDict):
    case_id: str
    customer_id: str
    ticket: str


class State(Input, total=False):
    skills: list[str]
    tool_calls: list[str]
    classification: dict
    question: str
    clarification: str
    evidence: list[dict]
    notes: str
    escalation_reason: str
    attempts: int
    result: dict
    evaluation: dict[str, Any]
    status: str
