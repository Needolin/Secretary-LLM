from __future__ import annotations

import re
from typing import Any

from Application.Agents.OrchestratorAgent.normalization import (
    WEEKDAY_ALIASES,
    normalise_text,
    parse_time_range,
)


_DAY_PATTERN = re.compile(
    r"(?<![а-яa-z0-9])(?P<day>"
    + "|".join(re.escape(value) for value in sorted(WEEKDAY_ALIASES, key=len, reverse=True))
    + r")(?![а-яa-z0-9])",
    re.IGNORECASE,
)
_DAY_CONNECTOR = re.compile(r"[\s,;/]*(?:и[\s,;/]*)?", re.IGNORECASE)


def _day_groups(text: str) -> list[list[tuple[int, int, int]]]:
    matches = list(_DAY_PATTERN.finditer(text))
    groups: list[list[tuple[int, int, int]]] = []
    for match in matches:
        day = WEEKDAY_ALIASES[normalise_text(match.group("day"))]
        current = (match.start(), match.end(), day)
        if groups and _DAY_CONNECTOR.fullmatch(text[groups[-1][-1][1]:match.start()]):
            groups[-1].append(current)
        else:
            groups.append([current])
    return groups


def _activity_title(clause: str) -> str | None:
    text = normalise_text(clause)
    choices = (
        (r"учеб|занятиями|занятие|урок", "Учёба"),
        (r"доктор|врач|прием|приём", "Доктор"),
        (r"дедушк", "Разговор с дедушкой"),
        (r"друз|прогул|гуля", "Прогулка с друзьями"),
        (r"трениров|спорт|зал", "Тренировка"),
        (r"работ", "Работа"),
        (r"рисован", "Рисование"),
        (r"встреч", "Встреча"),
        (r"чита", "Чтение"),
    )
    for pattern, title in choices:
        if re.search(pattern, text):
            return title
    # A quoted title is an explicit label and can be preserved.
    quoted = re.search(r'["«“]([^"»”]{1,100})["»”]', clause)
    return quoted.group(1).strip() if quoted else None


def parse_compound_week_schedule(command: str) -> list[dict[str, Any]] | None:
    """Extracts multiple explicit weekday/time/activity clauses from one command.

    Returns None when the message is not a clearly structured compound schedule
    command. It never guesses missing days, times or activity labels.
    """
    original = str(command or "").strip()
    text = normalise_text(original)
    if not text or not re.search(r"\b(?:состав\w*|создай|сделай)\b.{0,50}\bрасписани\w*\b", text):
        return None

    groups = _day_groups(text)
    if len(groups) < 2:
        return None

    # Every detected weekday group must be understood. Silently skipping a
    # malformed clause creates a plausible but incomplete schedule.
    activities: list[dict[str, Any]] = []
    for index, group in enumerate(groups):
        start_pos = group[0][0]
        end_pos = groups[index + 1][0][0] if index + 1 < len(groups) else len(text)
        clause = text[start_pos:end_pos].strip(" ,.;\n\t")
        time_range = parse_time_range(clause)
        title = _activity_title(clause)
        days = sorted({item[2] for item in group})
        if not days or time_range is None or title is None:
            excerpt = clause[:100].strip()
            raise ValueError(
                "Не удалось однозначно разобрать часть недельного расписания"
                + (f' («{excerpt}»)' if excerpt else "")
                + ". Для каждой группы дней укажите название события и один интервал времени. Ничего не сохранено."
            )
        start_minute, end_minute = int(time_range[0]), int(time_range[1])
        if not 0 <= start_minute < end_minute <= 1440:
            raise ValueError(
                f"Некорректный интервал для «{title}». Укажите время в пределах одного дня. Ничего не сохранено."
            )
        activities.append({
            "title": title,
            "days": days,
            "start_minute": start_minute,
            "end_minute": end_minute,
            "duration_minutes": end_minute - start_minute,
            "source_clause": clause,
        })

    if len(activities) < 2:
        return None

    # Require each detected day group to map cleanly to a separate activity;
    # otherwise let the normal single-intent path request clarification.
    parsed: list[dict[str, Any]] = []
    for activity in activities:
        for day in activity["days"]:
            parsed.append({
                "title": activity["title"],
                "description": "Повторяется каждую неделю",
                "day_index": day,
                "start_time_in_minutes": day * 1440 + activity["start_minute"],
                "end_time_in_minutes": day * 1440 + activity["end_minute"],
            })

    # Check all proposed intervals together, including different activities on the same day.
    proposed = sorted(parsed, key=lambda item: (item["day_index"], item["start_time_in_minutes"]))
    for previous, current in zip(proposed, proposed[1:]):
        if previous["day_index"] == current["day_index"] and current["start_time_in_minutes"] < previous["end_time_in_minutes"]:
            raise ValueError(
                f"В составном расписании есть пересечение: «{previous['title']}» и «{current['title']}». "
                "Уточните один из интервалов; ничего не сохранено."
            )
    return proposed
