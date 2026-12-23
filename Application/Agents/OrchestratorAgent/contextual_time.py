"""Resolve a change to an event's start time against actual calendar items.

Only one explicitly scoped operation is accepted here. A previous time is
a selection/consistency constraint, never the beginning of a new interval.
"""
from __future__ import annotations
import re
from .normalization import normalise_text, extract_named_weekdays, _clock_value
from .operation_router import mask, _commit
from Application.Agents.common.operation_plan import CalendarOperation

_CLOCK = r"(?P<h>\d{1,2})(?:(?:\s*:\s*|\s+)(?P<m>\d{2}))?(?:\s*час(?:а|ов)?)?\s*(?P<p>утра|утром|дня|днем|вечера|вечером|ночи|ночью)?"
_START = re.compile(r"^(?:(?:теперь|пожалуйста|давай)[, ]+)*(?:измени|поменяй|смести|передвинь|перенеси|перемести|сдвинь|установи|сделай|обнови)\s+(?:(?P<focus>его|ее|этого события|этой встречи)\s+)?(?:время\s+)?(?:начало|начала|старт|начальный час)\b")
_PRONOUN = re.compile(r"\b(?:этой|этого|этот|эту|это|ее|его|последн\w*)\b")

def _parse_clock(text):
    m=re.fullmatch(_CLOCK,text.strip())
    return _clock_value(m["h"],m["m"],m["p"]) if m else None

def _stem(token):
    for suffix in ("иями","ями","ами","ого","ему","ому","ыми","ими","ией","ов","ев","ей","ой","ая","яя","ое","ее","ый","ий","ую","юю","ом","ем","а","я","ы","и","у","ю","е","о","ь"):
        if token.endswith(suffix) and len(token)-len(suffix)>=3:return token[:-len(suffix)]
    return token

def _words(text):
    return {_stem(w) for w in re.findall(r"[а-яa-z0-9]{3,}",normalise_text(text))}

def dispatch_start_update(agent,command,sid,history,memory):
    masked,titles=mask(command)
    text=normalise_text(masked).strip(" .!?")
    match=_START.match(text)
    if not match or sid is None:return None
    rest=text[match.end():].strip()
    if match.group("focus"):rest=match.group("focus")+" "+rest
    if re.search(r"\b(?:дедлайн\w*|задач\w*|срок\w*)\b",rest):return None
    def clarify(message):
        return agent._result("clarification_required",message+" Ничего не изменено.")
    # Do not silently drop further actions or reinterpret an end/duration edit.
    dest=re.fullmatch(rf"(?P<target>.*?)\s+(?:с\s+(?P<old>{_CLOCK.replace('?P<h>','?P<oh>').replace('?P<m>','?P<om>').replace('?P<p>','?P<op>')})\s+)?(?:на|в|к)\s+(?P<new>{_CLOCK})(?:\s+(?:пожалуйста|сохранив длительность|не меняя длительность))?",rest)
    if not dest:
        return clarify("Уточните название события и точное новое время начала; остальные изменения задайте отдельно.")
    old=_clock_value(dest["oh"],dest["om"],dest["op"]) if dest["oh"] is not None else None
    new=_clock_value(dest["h"],dest["m"],dest["p"])
    if new is None or (dest["oh"] is not None and old is None):
        return clarify("Указано некорректное время.")
    target=dest["target"]
    # A misplaced 'с ...' must not become arbitrary title text.
    if re.search(r"\bс\s+\d|;|\b(?:удали|добавь|перекрась|измени|сократи|увеличь)\b",target):
        return clarify("Не удалось однозначно определить параметры изменения.")
    from Application.Database import database
    try: current=database.get_schedule(sid)
    except (ValueError, KeyError):return clarify("Расписание не найдено.")
    if current.get("period","Week")!="Week":return clarify("Выберите недельное расписание.")
    snapshot=current.get("events",[])
    events=[x for x in snapshot if x.get("type","event")=="event"]
    days=extract_named_weekdays(target)
    if len(days)>1:return clarify("Укажите один исходный день события.")
    if len(titles)>1:return clarify("Укажите одно событие.")
    relevant_words=_words(target)
    generic=_words("этого этой эту это его ее последний последнюю событие события встреча мероприятие") 
    if titles:
        candidates=[x for x in events if normalise_text(x["title"])==normalise_text(titles[0])]
    else:
        candidates=[x for x in events if _words(x["title"]) and _words(x["title"])<=relevant_words]
    if not candidates and not titles and _PRONOUN.search(target):
        eid,title,ambiguous=agent._resolve_recent_event_reference(history,memory)
        if ambiguous:return clarify("Последнее действие касалось нескольких событий. Укажите название и день.")
        # Explicit qualifiers must agree with the recent referent, even when title inflection was not recognised.
        if eid is not None:candidates=[x for x in events if x["id"]==eid and (not title or normalise_text(x["title"])==normalise_text(title))]
        elif title:candidates=[x for x in events if normalise_text(x["title"])==normalise_text(title)]
        # Never silently reinterpret "этой консультации" as an unrelated event.
        residual=relevant_words-generic-{_stem(w) for w in re.findall(r"[а-я]{3,}",'понедельник вторник среда среду четверг пятница пятницу суббота субботу воскресенье')}
        if residual:candidates=[x for x in candidates if residual<=_words(x["title"])]
    if not candidates:return clarify("Не нашёл событие. Напишите его название и, если нужно, день или текущее время.")
    if days:candidates=[x for x in candidates if x.get("day_index")==days[0]]
    if old is not None:candidates=[x for x in candidates if isinstance(x.get("start_time_in_minutes"),int) and x["start_time_in_minutes"]%1440==old]
    if not candidates:return clarify("Ни одно подходящее событие не имеет указанного дня или исходного времени.")
    if len(candidates)>1 and _PRONOUN.search(target):
        eid,_,ambiguous=agent._resolve_recent_event_reference(history,memory)
        focused=[x for x in candidates if x["id"]==eid] if not ambiguous and eid is not None else []
        if len(focused)==1:candidates=focused
    if len(candidates)>1:
        labels=[]
        for x in candidates[:6]:
            minute=x.get("start_time_in_minutes",0)%1440
            labels.append(f'«{x["title"]}» — {agent.WEEKDAYS[x["day_index"]]}, {minute//60:02d}:{minute%60:02d}')
        return clarify("Нашёл несколько вариантов: "+"; ".join(labels)+". Повторите команду, указав исходный день и время.")
    item=candidates[0];day=item["day_index"];duration=item["end_time_in_minutes"]-item["start_time_in_minutes"]
    if not 0<=new<new+duration<=1440:return clarify("Новое время выходит за границы дня.")
    operation=CalendarOperation(action="update",item_type="event",item_id=item["id"],
        values={"day_index":day,"start_time_in_minutes":day*1440+new,"end_time_in_minutes":day*1440+new+duration})
    try:return _commit(agent,sid,snapshot,[operation])
    except ValueError as exc:return clarify(str(exc))
