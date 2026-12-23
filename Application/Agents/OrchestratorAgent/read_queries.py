"""Read-only queries: answer from current records, never modify the schedule."""
from __future__ import annotations

import re
from Application.Agents.OrchestratorAgent.normalization import normalise_text, extract_weekday_indices
from Application.Database.database import BASE_COLOR_PALETTE


def answer_schedule_query(agent, command, items, schedule, history, memory):
    text = normalise_text(command)
    events = [x for x in items if x.get('type', 'event') == 'event']
    tasks = [x for x in items if x.get('type') == 'task']
    days = agent.WEEKDAYS
    day_count = {'Day': 1, 'Week': 7, 'Month': 28}.get(schedule.get('period'), 7)
    used = sorted({int(x['day_index']) for x in events if x.get('day_index') is not None})
    day_mentions = extract_weekday_indices(text)
    if 'выходн' in text:
        day_mentions = [5, 6]
    def day_name(i):
        return days[i % 7] if day_count <= 7 else f'день {i + 1}'
    def clock(value):
        return 'без времени' if value is None else f'{int(value) % 1440 // 60:02d}:{int(value) % 60:02d}'
    def color(x):
        value = x.get('color')
        return next((c['name'] for c in BASE_COLOR_PALETTE if str(c['value']).upper() == str(value).upper()), value or 'не задан')
    def label(x):
        title = f'«{x.get("title", "Без названия")}»'
        start, end = x.get('start_time_in_minutes'), x.get('end_time_in_minutes')
        if x.get('type') == 'task':
            return f'{title} — {x.get("deadline") or "без даты"}, {clock(start)}'
        d = x.get('day_index')
        return f'{title} — {day_name(int(d)) if d is not None else "без дня"}, {clock(start)}–{clock(end)}'
    def listing(records):
        return f"Найдено: {len(records)}. " + "; ".join(label(x) for x in records) if records else "Нет подходящих элементов."
    # Count questions are evaluated before entity references; no context from old writes.
    if re.search(r'сколько\s+(?:свободн\w*\s+дн|дн\w*\s+свободн)', text):
        return f'Свободных от событий дней: {max(0, day_count - len(used))}.'
    if re.search(r'какие\s+дни\s+занят', text):
        return 'Занятые дни: ' + (', '.join(day_name(i) for i in used) or 'нет') + '.'
    if 'сколько' in text and not re.search(r'длится|длительност|\b(?:минут\w*|час\w*)\b', text):
        # For a rejected atomic write the before and after counts coincide. If a
        # historical count is requested, use persisted mutation data when available.
        if re.search(r'событи', text) and re.search(r'дедлайн|задач', text):
            return f'Событий: {len(events)}. Дедлайнов: {len(tasks)}.'
        if re.search(r'дедлайн|задач', text):
            return f'Дедлайнов: {len(tasks)}.'
        if re.search(r'событи', text):
            return f'Событий: {len(events)}.'
    if re.search(r'перечисли\s+названия\s+событи', text):
        return 'Названия событий: ' + (', '.join(f'«{x["title"]}»' for x in events) or 'нет') + '.'
    if re.search(r'^(?:покажи|какие|что запланировано|что стоит)', text) and day_mentions and not re.search(r'цвет|длится|длительност', text):
        return listing([x for x in items if x.get('day_index') is not None and int(x['day_index']) % 7 in day_mentions])
    if re.search(r'^(?:покажи|перечисли|какие)', text) and not re.search(r'цвет|длится|длительност', text):
        quoted = re.findall(r'[«"]([^»"]+)[»"]', command)
        if quoted:
            found=[x for x in items if normalise_text(x["title"])==normalise_text(quoted[0])]
            return listing(found)
        if re.search(r'дедлайн|задач', text):
            return listing(tasks)
        if re.search(r'событи|расписани', text):
            return listing(events if 'событи' in text else items)
    # Conservative entity resolution: prefer explicit title, then description,
    # then last confirmed mutation. Read-only questions do not become mutations.
    pool = tasks if re.search(r'дедлайн|задач', text) else events
    matches = []
    explicit = []
    for x in pool:
        title = normalise_text(x.get('title', ''))
        if title and title in text:
            explicit.append(x)
    if explicit:
        matches = explicit
    else:
        words = set(re.findall(r'[а-яa-z0-9]{4,}', text))
        ignored = {'какой','какого','какие','какая','цвета','цвет','события','событий','событие','связанные','связанных','сколько','длится','занятие','минут','название','задачи','дедлайн','проверь','перекрашена','вместе','сейчас','какое','расписании','которое'}
        prefixes = {w[:4] for w in words - ignored}
        ranked = []
        for x in pool:
            title_words = set(re.findall(r'[а-яa-z0-9]{4,}', normalise_text(str(x.get('title',''))+' '+str(x.get('description','')))))
            score = len(prefixes & {w[:4] for w in title_words})
            if score:
                ranked.append((score, x))
        if ranked:
            maximum = max(score for score, _ in ranked)
            matches = [x for score, x in ranked if score == maximum]
    if not matches:
        if pool is tasks:
            task, ambiguous = agent._resolve_recent_task_reference(history, memory, {'events': items})
            if task:
                matches = [task]
        else:
            event_id, title, ambiguous = agent._resolve_recent_event_reference(history, memory)
            if event_id is not None:
                matches = [x for x in pool if int(x.get('id', -1)) == event_id]
            elif title:
                matches = [x for x in pool if normalise_text(x.get('title')) == normalise_text(title)]
        if not matches and len(pool) == 1:
            matches = pool
    if not matches:
        return 'Не удалось однозначно определить элемент расписания. Уточните название.'
    if 'цвет' in text or 'перекраш' in text:
        return '; '.join(f'«{x["title"]}» — {color(x)}' for x in matches) + '.'
    if re.search(r'длится|длительност|\b(?:минут\w*|час\w*)\b', text):
        def duration(x):
            a, b = x.get('start_time_in_minutes'), x.get('end_time_in_minutes')
            v = b - a if a is not None and b is not None else x.get('estimated_duration_minutes')
            return f'{v} мин' if v is not None else 'не указана'
        return '; '.join(f'«{x["title"]}»: длительность {duration(x)}' for x in matches) + '.'
    if 'день недели' in text:
        return '; '.join(f'«{x["title"]}» — {day_name(int(x["day_index"]))}' for x in matches if x.get('day_index') is not None) or 'День не указан.'
    if 'название' in text or 'срок' in text:
        return listing(matches)
    return None
