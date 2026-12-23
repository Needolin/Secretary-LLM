"""Typed, bounded local calendar operations. Never execute arbitrary model output."""
from __future__ import annotations
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

class CalendarOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["create", "update", "delete"]
    item_type: Literal["event", "task"]
    item_id: int | None = Field(default=None, gt=0)
    values: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def fields(self):
        allowed = {"title", "description", "day_index", "start_time_in_minutes", "end_time_in_minutes", "color"}
        if self.item_type == "task":
            allowed |= {"deadline", "priority", "status", "estimated_duration_minutes"}
        if set(self.values) - allowed:
            raise ValueError("Неподдерживаемые поля операции")
        if self.action == "create":
            if self.item_id is not None or not self.values.get("title"):
                raise ValueError("Создание требует название и не принимает ID")
        elif self.item_id is None:
            raise ValueError("Изменение требует существующий ID")
        if self.action == "delete" and self.values:
            raise ValueError("Удаление не принимает поля")
        if self.action == "update" and not self.values:
            raise ValueError("Изменение требует поля")
        return self

def validate_new_overlaps(before: list[dict], after: list[dict]) -> None:
    """Reject new overlaps, not pre-existing conflicts untouched by the request."""
    old = {x["id"]: x for x in before}
    intervals = []
    for x in after:
        a, b = x.get("start_time_in_minutes"), x.get("end_time_in_minutes")
        if not isinstance(a, int) or not isinstance(b, int) or b <= a:
            continue  # date-only and point deadlines are not occupied intervals
        intervals.append((a, b, x))
    def timed_fields(x):
        return x.get("start_time_in_minutes"), x.get("end_time_in_minutes")
    for pos,(a,b,x) in enumerate(intervals):
        for c,d,y in intervals[pos+1:]:
            if a < d and c < b and (
                x["id"] not in old or y["id"] not in old or
                timed_fields(x)!=timed_fields(old[x["id"]]) or
                timed_fields(y)!=timed_fields(old[y["id"]])
            ):
                raise ValueError(f"Конфликт: «{x['title']}» пересекается с «{y['title']}». Ничего не изменено.")
