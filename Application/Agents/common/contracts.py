"""Shared, typed hand-off contract between the orchestrator and specialist agents.

An agent receives natural-language instructions together with bounded, structured
context. The instruction explains the goal; the context carries trusted facts;
constraints define what the agent is not allowed to change.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AgentTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instruction: str = Field(min_length=1, max_length=1600)
    user_request: str = Field(default="", max_length=2000)
    context: dict[str, Any] = Field(default_factory=dict)
    constraints: list[str] = Field(default_factory=list, max_length=20)
    expected_output: str = Field(default="Проверенный результат выполнения поручения.", max_length=500)

    @field_validator("instruction")
    @classmethod
    def instruction_must_not_be_blank(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("Поручение агента не должно быть пустым.")
        return clean


def make_agent_task(
    *,
    instruction: str,
    user_request: str = "",
    context: dict[str, Any] | None = None,
    constraints: list[str] | None = None,
    expected_output: str = "Проверенный результат выполнения поручения.",
) -> dict[str, Any]:
    """Return a JSON-ready AgentTask envelope for a specialist LLM."""
    return AgentTask(
        instruction=instruction,
        user_request=user_request,
        context=context or {},
        constraints=constraints or [],
        expected_output=expected_output,
    ).model_dump()
