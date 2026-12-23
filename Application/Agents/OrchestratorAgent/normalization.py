from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any

WEEKDAYS = (
    "понедельник", "вторник", "среда", "четверг",
    "пятница", "суббота", "воскресенье",
)

WEEKDAY_ALIASES: dict[str, int] = {
    "понедельник": 0, "понедельника": 0, "понедельнику": 0, "понедельникам": 0, "пн": 0,
    "вторник": 1, "вторника": 1, "вторнику": 1, "вторникам": 1, "вт": 1,
    "среда": 2, "среду": 2, "среды": 2, "среде": 2, "средам": 2, "ср": 2,
    "четверг": 3, "четверга": 3, "четвергу": 3, "четвергам": 3, "чт": 3,
    "пятница": 4, "пятницу": 4, "пятницы": 4, "пятнице": 4, "пятницам": 4, "пт": 4,
    "суббота": 5, "субботу": 5, "субботы": 5, "субботе": 5, "субботам": 5, "сб": 5,
    "воскресенье": 6, "воскресенья": 6, "воскресенью": 6, "воскресенье": 6,
    "воскресеньям": 6, "воскресенье": 6, "вс": 6, "вск": 6, "вскр": 6,
}

COLOR_ALIASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("лаванд", "фиолет", "сирен"), "#A78BFA"),
    (("голуб", "син", "blue"), "#38BDF8"),
    (("бирюз", "тиффани"), "#2DD4BF"),
    (("мятн", "зелен", "зелён"), "#4ADE80"),
    (("желт", "жёлт"), "#FACC15"),
    (("оранж",), "#FB923C"),
    (("красн", "ал", "коралл"), "#FB7185"),
    (("розов", "пинк"), "#F472B6"),
)


def normalise_text(value: str) -> str:
    return str(value or "").casefold().replace("ё", "е")


def _has_phrase(text: str, phrase: str) -> bool:
    return bool(re.search(rf"(?<![а-яa-z0-9]){re.escape(phrase)}(?![а-яa-z0-9])", text))


def extract_named_weekdays(value: str) -> list[int]:
    text = normalise_text(value)
    return sorted({
        day for alias, day in WEEKDAY_ALIASES.items()
        if _has_phrase(text, alias)
    })


def extract_weekday_indices(value: str) -> list[int]:
    text = normalise_text(value)

    if re.search(r"\b(?:каждый день|ежедневно|во все дни|все дни недели|каждые дни недели|без выходных)\b", text):
        return list(range(7))
    if re.search(
        r"\b(?:во все будние дни|все будние дни|по будням|в будни|каждый будний день|каждые будни|в будние дни|в рабочие дни|по рабочим дням)\b",
        text,
    ) or re.search(r"\bс\s*(?:понедельника|пн)\s*(?:по|до|-)\s*(?:пятницу|пятница|пт)\b", text):
        return [0, 1, 2, 3, 4]
    if re.search(r"\b(?:по выходным|каждые выходные|в выходные дни|на выходных|в выходные)\b", text):
        return [5, 6]

    return extract_named_weekdays(text)


def _clock_value(hour: str, minute: str | None, period: str | None = None) -> int | None:
    h = int(hour)
    m = int(minute or 0)
    if not (0 <= h <= 23 and 0 <= m <= 59):
        return None

    qualifier = normalise_text(period or "")
    if qualifier in {"утра", "утром", "ночи", "ночью"}:
        if h == 12:
            h = 0
    elif qualifier in {"вечера", "вечером"}:
        if 1 <= h <= 11:
            h += 12
    elif qualifier in {"дня", "днем"}:
        # In Russian, "3 часа дня" means 15:00, while "11 дня"
        # conventionally still means 11:00 rather than 23:00.
        if 1 <= h <= 6:
            h += 12

    return h * 60 + m


def parse_time_range(value: str) -> tuple[int, int] | None:
    """Parses numeric and Russian-qualified ranges, e.g. 08:00–11:00 or 8 утра до 11 дня."""
    text = normalise_text(value)
    clock_template = (
        r"(?P<PH>\d{1,2})"
        r"(?:(?:\s*:\s*|\s+)(?P<PM>\d{2}))?"
        r"(?:\s*час(?:а|ов)?)?"
        r"\s*(?P<PP>утра|утром|дня|днем|вечера|вечером|ночи|ночью)?"
    )
    first_clock = clock_template.replace("PH", "h1").replace("PM", "m1").replace("PP", "p1")
    second_clock = clock_template.replace("PH", "h2").replace("PM", "m2").replace("PP", "p2")
    pattern = re.compile(
        r"(?<!\d)(?:с\s*)?"
        + first_clock
        + r"\s*(?:до|[-–—])\s*"
        + second_clock
        + r"(?!\d)"
    )
    match = pattern.search(text)
    if not match:
        return None
    start = _clock_value(match.group("h1"), match.group("m1"), match.group("p1"))
    end = _clock_value(match.group("h2"), match.group("m2"), match.group("p2"))
    if start is None or end is None or end <= start:
        return None
    return start, end


def parse_single_time(value: str) -> int | None:
    text = normalise_text(value)
    suffix = r"(?:\s*час(?:а|ов)?)?\s*(?P<p>утра|утром|дня|днем|вечера|вечером|ночи|ночью)?"
    patterns = (
        r"\b(?:в|с|к|начало\s+в|начинать\s+в|начинается\s+в|старт\s+в)\s*"
        r"(?P<h>\d{1,2})(?:(?:\s*:\s*|\s+)(?P<m>\d{2}))?" + suffix + r"\b",
        # "до 17 00" is a common deadline-time phrasing. Require minutes here
        # so "сдвинь на 15 минут" is never misread as 15:00.
        r"\bдо\s*(?P<h>\d{1,2})(?:\s*:\s*|\s+)(?P<m>\d{2})" + suffix + r"\b",
        r"\b(?P<h>\d{1,2}):(?P<m>\d{2})" + suffix + r"\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            minute = _clock_value(match.group("h"), match.groupdict().get("m"), match.groupdict().get("p"))
            if minute is not None:
                return minute
    if re.fullmatch(r"\s*\d{1,2}\s*", text):
        return _clock_value(text.strip(), None)
    return None


def parse_duration_minutes(value: str, default: int = 60) -> int:
    """Extracts duration without mistaking clock times and range ends for durations."""
    text = normalise_text(value)

    explicit_patterns = (
        r"\b(?:на|по|длительностью|длительность|в течение)\s+(\d{1,3})\s*(?:минут|мин)\b",
        r"\b(?:на|по|длительностью|длительность|в течение)\s+(\d+(?:[.,]\d+)?)\s*(?:час|часа|часов|ч)\b",
    )
    for index, pattern in enumerate(explicit_patterns):
        match = re.search(pattern, text)
        if match:
            number = float(match.group(1).replace(",", "."))
            minutes = round(number if index == 0 else number * 60)
            return min(1440, max(1, minutes))

    # Bare "2 часа" is a duration, but "до 14 часов" and "в 12 часов" are clock references.
    bare_minutes = re.search(r"(?<![\d:])(?<!до )(?<!с )(?<!в )(\d{1,3})\s*(?:минут|мин)\b", text)
    if bare_minutes:
        return min(1440, max(1, int(bare_minutes.group(1))))
    bare_hours = re.search(
        r"(?<![\d:])(?<!до )(?<!с )(?<!в )(\d+(?:[.,]\d+)?)\s*(?:час|часа|часов)\b",
        text,
    )
    if bare_hours:
        number = float(bare_hours.group(1).replace(",", "."))
        return min(1440, max(1, round(number * 60)))

    for phrase, minutes in (
        ("полтора часа", 90), ("полторачаса", 90), ("полчаса", 30),
        ("два часа", 120), ("три часа", 180), ("час", 60),
    ):
        if phrase in text:
            return minutes
    return default


def extract_color(value: str) -> str | None:
    text = normalise_text(value)
    for aliases, color in COLOR_ALIASES:
        if any(re.search(r"(?<![а-яa-z])" + re.escape(alias) + (r"(?:ый|ая|ое|ого|ым|ую|ые)\b" if alias == "ал" else r"[а-яa-z]*\b"), text) for alias in aliases):
            return color
    return None


def extract_deadline_date(value: str, now: datetime) -> date | None:
    text = normalise_text(value)
    for candidate in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text):
        try:
            return date.fromisoformat(candidate)
        except ValueError:
            pass
    match = re.search(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b", text)
    if match:
        try:
            return date(int(match.group(3)), int(match.group(2)), int(match.group(1)))
        except ValueError:
            return None

    today = now.date()
    if re.search(r"\bпослезавтра\b", text):
        return today + timedelta(days=2)
    if re.search(r"\bзавтра\b", text):
        return today + timedelta(days=1)
    if re.search(r"\bсегодня\b", text):
        return today

    weekdays = extract_named_weekdays(text)
    if not weekdays:
        return None
    target_weekday = weekdays[0]
    if re.search(r"\bследующ\w*\s+(?:" + "|".join(re.escape(a) for a in WEEKDAY_ALIASES) + r")\b", text):
        return today - timedelta(days=today.weekday()) + timedelta(days=7 + target_weekday)
    days_ahead = (target_weekday - today.weekday()) % 7
    clock = parse_single_time(text)
    if days_ahead == 0 and clock is not None:
        current_minute = now.hour * 60 + now.minute
        if clock < current_minute:
            days_ahead = 7
    return today + timedelta(days=days_ahead)


def extract_quoted_title(value: str) -> str | None:
    match = re.search(r'["«“](.{1,160}?)["»”]', str(value or ""))
    return match.group(1).strip() if match else None


def extract_event_title(value: str) -> str | None:
    quoted = extract_quoted_title(value)
    if quoted:
        return quoted
    text = str(value or "").strip()
    match = re.search(r"\b(?:событие|мероприятие)\s+(.+)$", text, re.IGNORECASE)
    if not match:
        return None
    title = match.group(1)
    stop_patterns = (
        r"\s+(?:в|на)\s+(?:понедельник\w*|вторник\w*|сред\w*|четверг\w*|пятниц\w*|суббот\w*|воскресень\w*|пн|вт|ср|чт|пт|сб|вс|вскр?)\b",
        r"\s+(?:с\s*)?\d{1,2}(?::\d{2}|\s+\d{2})?\s*(?:до|[-–—])\s*\d{1,2}",
        r"\s+в\s+\d{1,2}(?::\d{2}|\s+\d{2})?\b",
        r"\s+(?:каждый день|ежедневно|по будням|во все будние дни)\b",
    )
    for pattern in stop_patterns:
        title = re.split(pattern, title, maxsplit=1, flags=re.IGNORECASE)[0]
    title = re.sub(r"\s+(?:и\s+)?(?:цвет|сделай|окрась).*$", "", title, flags=re.IGNORECASE)
    title = title.strip(" \t\n\r,.;:—-«»\"'")
    return title[:160] if title else None


def extract_task_title(value: str) -> str | None:
    quoted = extract_quoted_title(value)
    if quoted:
        return quoted
    text = str(value or "").strip()
    match = re.search(r"\b(?:дедлайн|задач[ауи]?|дело)\s+(?:по\s+)?(.+)$", text, re.IGNORECASE)
    if not match:
        return None
    title = match.group(1)
    stop_patterns = (
        r"\s+(?:в|на|до|к)\s+(?:понедельник\w*|вторник\w*|сред\w*|четверг\w*|пятниц\w*|суббот\w*|воскресень\w*|пн|вт|ср|чт|пт|сб|вс|вскр?)\b",
        r"\s+(?:в|на|до|к)\s+\d{1,2}[./]\d{1,2}[./]\d{2,4}\b",
        r"\s+(?:в|на|до|к)\s+\d{4}-\d{2}-\d{2}\b",
        r"\s+в\s+\d{1,2}(?::\d{2}|\s+\d{2})?\b",
        r"\s+и\s+(?:сделай|поставь|окрась|выдели).*$",
        r"\s+(?:красн|син|голуб|зелен|зелён|желт|жёлт|розов|оранж|фиолет|лаванд|бирюз).*$",
    )
    for pattern in stop_patterns:
        title = re.split(pattern, title, maxsplit=1, flags=re.IGNORECASE)[0]
    # A colour descriptor is a property of the task, not its title. In
    # particular, "поставь дедлайн кораллового цвета на воскресенье" must not
    # create a task literally named "кораллового цвета".
    title = re.sub(
        r"^(?:красн|ал|коралл|син|голуб|зелен|зелён|желт|жёлт|розов|"
        r"оранж|фиолет|лаванд|бирюз)\w*\s+цвет(?:а|ом|е)?\b\s*",
        "",
        title,
        flags=re.IGNORECASE,
    )
    title = title.strip(" \t\n\r,.;:—-«»\"'")
    # Convert common subject names after "дедлайн по ..." to readable titles.
    # Keep the original text for unknown subjects rather than guessing a declension.
    canonical_subjects = {
        "программированию": "Программирование",
        "математике": "Математика",
        "физике": "Физика",
        "истории": "История",
        "английскому": "Английский",
        "английскому языку": "Английский язык",
        "русскому": "Русский",
        "русскому языку": "Русский язык",
        "литературе": "Литература",
        "химии": "Химия",
        "биологии": "Биология",
    }
    title_key = normalise_text(title)
    if title_key in canonical_subjects:
        title = canonical_subjects[title_key]
    elif title.casefold().startswith("сдаче "):
        title = "Сдача " + title[6:]
    return title[:160] if title else None
