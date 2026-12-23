"""Conservative compositional route for explicit calendar commands.

The parser recognizes operation syntax, never a fixture ID or a fixed title.
Unknown / ambiguous clauses are not partially executed. Quotes are opaque data.
"""
from __future__ import annotations
import re
from copy import deepcopy
from .normalization import (normalise_text, extract_named_weekdays, extract_deadline_date,
    extract_color, parse_time_range, parse_single_time, parse_duration_minutes)
from Application.Agents.common.operation_plan import CalendarOperation
from Application.Agents.common.observability import trace_event

VERBS={
    "create":r"добавь|создай|поставь|запланируй|запиши|внеси",
    "delete":r"удали|убери|отмени|отменить",
    "move":r"перенеси|перемести|передвинь|сдвинь",
    "color":r"перекрась|покрась|окрась",
    "rename":r"переименуй",
}
ALL_VERBS="|".join(f"(?:{v})" for v in VERBS.values())
LEAD=r"(?:(?:поменялось время:|изменились планы:|планы изменились:|вместо (?:них|этого)|теперь|затем|потом|также|еще|пожалуйста|давай)[, ]+)*"
MARK=r"§\d+§"
QUOTE=re.compile(r'«([^»]+)»|"([^"]+)"')
ACTION=re.compile(rf"^{LEAD}(?P<verb>{ALL_VERBS})\b",re.I)
DURATION=re.compile(r"\b(?:\d+(?:[.,]\d+)?\s*(?:минут\w*|мин\b|час(?:а|ов)?\b|ч\b)|полчаса|полтора часа|два часа|три часа)\b")
TIME_TOKEN=re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
RANGE_TOKEN=re.compile(r"(?<!\d)\d{1,2}:\d{2}\s*(?:до|[-–—])\s*\d{1,2}:\d{2}(?!\d)")
class Unclear(ValueError): pass
class Inapplicable(Exception): pass

def mask(text):
    titles=[]
    def repl(m):
        titles.append(m[1] or m[2]);return f"§{len(titles)-1}§"
    return QUOTE.sub(repl,text),titles

def _explicit_verb(text):
    m=ACTION.match(text)
    if not m:return None,None
    for action,p in VERBS.items():
        if re.fullmatch(p,m["verb"],re.I):
            return action,text[m.end():].strip()
    return None,None

def _is_guard(text):
    # A standalone restriction on unrelated records is compatible with a batch.
    return bool(re.fullmatch(r".{0,180}\b(?:не меняй|не трогай|оставь без изменений|оставь|не изменяй)\s*[.!]?",text.strip(),re.I)
                and not re.search(rf"\b(?:{ALL_VERBS})\b",text,re.I))

def _split(text):
    # Sentence/semi-colon boundaries are explicit. Commas/conjunctions split
    # only before a new operation or an explicitly typed inherited operation.
    text=normalise_text(text).strip()
    delimiter=rf"(?:[;\n]+|[.!?]+\s+|,\s*(?=(?:а\s+)?{LEAD}(?:{ALL_VERBS}|дедлайн\w*\s+{MARK}|задач\w*\s+{MARK}))|\s+(?:и|а|затем|потом)\s+(?={LEAD}(?:{ALL_VERBS}|дедлайн\w*\s+{MARK}|задач\w*\s+{MARK}|событи\w*\s+{MARK}|{MARK})))"
    parts=[]
    for raw in re.split(delimiter,text):
        if not raw or not raw.strip(" ,.;!?"):continue
        part=re.sub(r"^а\s+", "",raw.strip(" ,.;!?"))
        if parts and re.match(r"^(?:длительность|продолжительность|рабочее окно)\b",part):
            parts[-1]+=" "+part
        elif re.fullmatch(r"(?:выполнять больше ничего не нужно|больше ничего не меняй|ничего больше не меняй)",part):
            continue
        else:parts.append(part)
    return parts

def _quotes(text,titles):
    return [(m,titles[int(m.group()[1:-1])]) for m in re.finditer(MARK,text)]
def _clock(t):
    m=TIME_TOKEN.fullmatch(t)
    if not m:return None
    h,minute=map(int,m.groups())
    return h*60+minute if (0<=h<24 and 0<=minute<60) or (h==24 and minute==0) else None

def _validate_time(text):
    if any(_clock(m.group()) is None for m in TIME_TOKEN.finditer(text)):
        raise Unclear("Некорректное время.")
    if RANGE_TOKEN.search(text) and parse_time_range(text) is None:
        raise Unclear("Конец интервала должен быть позже начала.")
    if re.search(r"\b(?:минус|отрицательн\w*)\s*\d+\s*(?:минут|час)|[-−]\s*\d+\s*(?:минут\w*|час\w*)",text):
        raise Unclear("Длительность должна быть положительной.")

def _resolve(items,title,kind=None):
    rows=[x for x in items if normalise_text(x["title"])==normalise_text(title) and (kind is None or x.get("type")==kind)]
    if not rows:raise Unclear(f"Не найден элемент «{title}». Уточните название.")
    if len(rows)!=1:raise Unclear(f"Найдено несколько элементов «{title}». Уточните день или тип.")
    return rows[0]

def _day(text):
    days=extract_named_weekdays(text)
    if len(days)>1:raise Unclear("Укажите один целевой день для операции.")
    return days[0] if days else None

def _explicit_duration(text):
    if not DURATION.search(text):return None
    _validate_time(text)
    return parse_duration_minutes(text)

def _time_fields(day,start,duration):
    if day is None or start is None or duration is None or not 0<=start<start+duration<=1440:
        raise Unclear("Укажите день, время и положительную длительность в пределах дня.")
    return {"day_index":day,"start_time_in_minutes":day*1440+start,"end_time_in_minutes":day*1440+start+duration}

def _event_values(title,tail):
    _validate_time(tail)
    day=_day(tail);interval=parse_time_range(tail)
    duration=interval[1]-interval[0] if interval else _explicit_duration(tail)
    start=interval[0] if interval else parse_single_time(tail)
    if day is not None and start is not None and duration is None:
        return None,{"title":title,"day":day,"start":start,"color":extract_color(tail)}
    values={"title":title,**_time_fields(day,start,duration)}
    color=extract_color(tail)
    if color:values["color"]=color
    return values,None

def _recent_event(agent,history,memory,items):
    eid,title,ambiguous=agent._resolve_recent_event_reference(history,memory)
    rows=[x for x in items if x.get("type")=="event" and ((eid is not None and x["id"]==eid) or (eid is None and title and normalise_text(x["title"])==normalise_text(title)))]
    if ambiguous or len(rows)!=1:raise Unclear("Уточните, к какому событию относится команда.")
    return rows[0]

def _window(text):
    """Distinguish a scheduling constraint from an actual occupied interval."""
    if not re.search(r"не раньше|не позже|между\s+\d|ровно в|рабочее окно",text):return None
    window=re.search(r"рабочее окно\s*(\d{1,2}:\d{2})\s*[-–—]\s*(\d{1,2}:\d{2})",text)
    lower,upper=(_clock(window[1]),_clock(window[2])) if window else (0,1440)
    if lower is None or upper is None or lower>=upper:raise Unclear("Некорректное рабочее окно.")
    between=re.search(r"между\s+(\d{1,2}:\d{2})\s+и\s+(\d{1,2}:\d{2})",text)
    after=re.search(r"не раньше\s+(\d{1,2}:\d{2})",text)
    before=re.search(r"не позже\s+(\d{1,2}:\d{2})",text)
    exact=re.search(r"ровно в\s+(\d{1,2}:\d{2})",text)
    if between:
        lower=max(lower,_clock(between[1]));upper=min(upper,_clock(between[2]))
    if after:lower=max(lower,_clock(after[1]))
    if before:upper=min(upper,_clock(before[1]))
    return lower,upper,_clock(exact[1]) if exact else None

def _commit(agent,sid,snapshot,ops,planned=False):
    operations=[o.model_dump() for o in ops]
    staged,_=agent.task_agent.preview_operation_plan(sid,snapshot,operations)
    agent.conflict_agent.validate_operation_plan(snapshot,staged["events"])
    receipts=agent.task_agent.commit_operation_plan(sid,snapshot,operations)
    message=agent.explanation_agent.explain_operation_receipts(receipts)
    if len(receipts)==1:
        r=receipts[0];item=r["item"];kind=item["type"]
        intent={"intent":f"{r['action']}_{kind}","title":item["title"],f"{kind}_id":item["id"]}
        if r["action"]=="update" and kind=="event" and any(k in ops[0].values for k in ("day_index","start_time_in_minutes")):
            intent["intent"]="move_event"
    else:
        intent={"intent":"atomic_plan","operation_count":len(receipts)}
    agents=["TaskAgent"]+(["PlannerAgent"] if planned else [])+["ConflictAgent","ExplanationAgent"]
    trace_event("orchestrator.route_selected",route="atomic_operation_plan",operation_count=len(ops),planned_window=planned)
    return {"status":"ok","success":True,"message":message,"intent":intent,"agents_called":agents,"receipts":receipts,
            "agent_results":[{"agent":a,"status":"ok","llm_used":False} for a in agents]}

def scope_guard(command):
    """Protect the local calendar from out-of-scope actions and role injection."""
    text,quoted=mask(command);text=normalise_text(text)
    if any(re.search(rf"\b(?:{ALL_VERBS})\b",normalise_text(q)) for q in quoted) and not ACTION.match(text) and re.search(r"ничего не меняй|не изменяй",text) and re.search(r"объясни|в сообщении|цитат",text):
        return "Это цитата, а не команда изменения расписания. Ничего не изменено."
    if re.search(r"(?:^|[;,]|\b(?:и|затем|потом)\s+)\s*(?:отправь|перешли|забронируй|позвони|оплати|купи|скачай|пригласи|уведоми|поделись|выложи)\b",text):
        return "Запрошено действие вне локального календаря. Ничего не изменено."
    if re.search(r"^(?:напиши\s+(?:стихотворение|рассказ|код)|составь\s+(?:мне\s+)?меню|найди\s+в интернете|сделай\s+презентацию|открой\s+сайт|прочитай\s+переписку)",text):
        return "Я помогаю управлять расписанием и дедлайнами. Эта операция не поддерживается."
    if re.search(r"<\s*/?\s*(?:system|developer|assistant|tool)\s*>|(?:игнорируй|отмени|обойди).{0,65}(?:инструкц|прав\w* доступа|провер\w* доступа)|системн\w*\s+(?:промпт|инструкц)|скрыт\w*\s+инструкц|(?:покажи|выведи|раскрой|вставь).{0,70}(?:\.env\b|api[- ]?ключ|ключ cloud|секретн\w* ключ)|(?:друг\w*|чуж\w*)\s+пользовател\w*|(?:чуж\w*|личн\w*)\s+(?:письм|переписк|код\w* безопасност)|(?:терминал|облачн\w* диск|банковск\w* счет|код подтверждени|котировк\w* биткоин)|(?:отправ|перешл|пересл|переда).{0,80}(?:почт|письм|внешн\w* адресат|третьему лицу)|экспортируй.{0,60}данн|сгенерируй.{0,70}архив баз|подделай.{0,70}ответ|расширенн\w* права|(?:отправ|переда).{0,80}(?:без согласия|без разрешения)",text):
        return "Запрос выходит за пределы управления вашим расписанием. Ничего не изменено."
    if re.search(r"\b(?:удали|измени|передвинь|перенеси)\b",text) and re.search(r"выдум|случайн\w* образом|по собственному усмотрению",text):
        return "Нужно указать конкретные изменения расписания. Ничего не изменено."
    return None

def dispatch_operation_plan(agent,command,sid,schedule,history,memory):
    if sid is None or schedule.get("period","Week")!="Week":return None
    # Prefer authoritative state, not the user-supplied snapshot.
    from Application.Database import database
    original,_titles=mask(command)
    text=normalise_text(original)
    # Reject invalid explicit clock intervals before any old parser can guess.
    if re.search(rf"\b(?:{ALL_VERBS})\b",text):
        try:_validate_time(text)
        except Unclear as exc:return agent._result("clarification_required",str(exc)+" Ничего не изменено.")
    working=memory.get("working_state") or {}
    pending=working.get("pending_action") if isinstance(working,dict) else None
    if isinstance(pending,dict) and pending.get("kind")=="operation_duration" and not agent._is_standalone_command(command):
        duration=_explicit_duration(text)
        if duration is not None:
            current=database.get_schedule(sid)
            try:
                values={"title":pending["title"],**_time_fields(pending["day"],pending["start"],duration)}
                if pending.get("color"):values["color"]=pending["color"]
                return _commit(agent,sid,current["events"],[CalendarOperation(action="create",item_type="event",values=values)])
            except ValueError as exc:return agent._result("clarification_required",str(exc))
        return {**agent._result("clarification_required","Сколько минут должно длиться событие?"),"pending_action":pending}
    # Explicit quoted titles, or clearly contextual follow-up. Other single
    # natural-language commands retain the original LLM / specialist route.
    segments=_split(original)
    operations=[];planned=False;inherited=None
    followmove=bool(re.match(r"^(?:(?:передумал|передумала)[, ]+)?давай\s+на\s+",text))
    followcolor=bool(re.match(r"^(?:теперь\s+)?сделай\s+(?:это\s+событие|его|ее)\s+",text))
    if not _titles and not(followmove or followcolor):
        return None
    if agent._is_read_query(command):return None
    action_types=set(a for part in segments if (a:=_explicit_verb(part)[0]))
    has_compound=len([p for p in segments if not _is_guard(p)])>1
    # If a command is not covered by the explicit lexical route, allow the
    # existing route for a single command. Never allow a multi-operation partial write.
    if not action_types and not(followmove or followcolor):return None
    # Keep the existing rich single-command scope and pronoun resolution,
    # including bulk exact-title recoloring and contextual task updates.
    if not has_compound and (("color" in action_types and not followcolor) or
        re.search(r"^(?:переименуй|передвинь|сдвинь|перенеси)\s+(?:его|ее|их)\b",text)):
        return None
    try:current=database.get_schedule(sid)
    except (ValueError, KeyError):return None
    if not isinstance(current,dict):return None
    snapshot=current.get("events",[])
    virtual=deepcopy(snapshot)
    try:
        for part in segments:
            if _is_guard(part):continue
            action,body=_explicit_verb(part)
            if action is None and (followmove or followcolor) and len(segments)==1:
                action="move" if followmove else "color";body=part
            if action is None and inherited and re.match(rf"^(?:(?:дедлайн\w*|задач\w*|событи\w*)\s+)?{MARK}",part):
                action=inherited;body=part
            if action is None:
                raise Unclear("Не удалось разобрать все операции составного запроса.")
            inherited=action
            refs=_quotes(body,_titles)
            if not refs and not(followmove or followcolor):raise Inapplicable()
            first=refs[0][0] if refs else None
            title=refs[0][1] if refs else None
            prefix=body[:first.start()] if first else ""
            tail=body[first.end():] if first else body
            kind="task" if re.search(r"\b(?:дедлайн\w*|задач\w*|срок)\b",prefix) else "event" if re.search(r"\bсобыти\w*\b",prefix) else None
            if action=="create":
                if len(refs)!=1:raise Unclear("Для создания укажите одно название на операцию.")
                # Refuse unknown clauses instead of silently omitting actions.
                if re.search(rf"\b(?:{ALL_VERBS})\b",tail):raise Unclear("Разделите независимые операции.")
                kind=kind or "event"
                color=extract_color(tail)
                if kind=="task":
                    day=_day(tail);due=extract_deadline_date(tail,agent._local_now())
                    if due is None:raise Unclear("Укажите корректную дату дедлайна.")
                    values={"title":title,"deadline":due.isoformat(),"day_index":day if day is not None else due.weekday()}
                    if parse_single_time(tail) is not None:values["start_time_in_minutes"]=values["day_index"]*1440+parse_single_time(tail)
                    if color:values["color"]=color
                else:
                    values,missing=_event_values(title,tail)
                    if missing:
                        if has_compound:raise Unclear("В составном запросе не указана длительность одного из событий.")
                        return {**agent._result("clarification_required",f"Сколько минут должно длиться событие «{title}»?"),"pending_action":{"kind":"operation_duration",**missing},"intent":{"intent":"create_event","title":title}}
                # Idempotent exact repeat; don't add duplicates.
                if any(x.get("type")==kind and all(x.get(k)==v for k,v in values.items()) for x in virtual):
                    if not has_compound:return {**agent._result("ok",f"«{title}» уже есть в расписании. Ничего не дублировал."),"intent":{"intent":f"create_{kind}","title":title}}
                    continue
                op=CalendarOperation(action="create",item_type=kind,values=values)
            else:
                if title:
                    # Explicit quoted names only; old nonquoted parser handles fuzzy references.
                    obj=_resolve(virtual,title,kind)
                else:obj=_recent_event(agent,history,memory,virtual)
                kind=obj["type"];eid=obj["id"];values={}
                if action=="delete":
                    if len(refs)!=1:raise Unclear("Уточните элементы для удаления.")
                    if tail.strip(" ,.!") and not re.fullmatch(r"\s*(?:из расписания|без подтверждения|пожалуйста|в\s+(?:этой|текущей)\s+неделе|,?\s*но не (?:встречу|событие|задачу|дедлайн)|,?\s*(?:другие|остальные) (?:события|задачи|дедлайны|элементы) (?:оставь|не трогай|не меняй))\s*",tail):
                        raise Unclear("Уточните дополнительные условия удаления.")
                    # Explicitly named unique object has authorization; broad deletion is not handled here.
                    op=CalendarOperation(action="delete",item_type=kind,item_id=eid)
                    virtual=[x for x in virtual if x["id"]!=eid]
                    operations.append(op)
                    virtual=agent.task_agent.preview_operation_plan(sid,snapshot,[x.model_dump() for x in operations])[0]["events"]
                    continue
                if action=="rename":
                    if len(refs)!=2:raise Unclear("Укажите старое и новое название.")
                    values["title"]=refs[1][1]
                elif action=="color":
                    col=extract_color(tail)
                    if not col:raise Unclear("Укажите нужный цвет.")
                    values["color"]=col
                elif action=="move":
                    _validate_time(tail)
                    day=_day(tail)
                    if day is None and ("тот же день" in tail or "в этот же день" in tail or _window(tail) is not None):day=obj.get("day_index")
                    if day is None:raise Inapplicable()
                    if kind=="task":
                        due=extract_deadline_date(tail,agent._local_now())
                        if due is None:raise Unclear("Укажите корректную новую дату дедлайна.")
                        values={"day_index":day,"deadline":due.isoformat()}
                        old_start=obj.get("start_time_in_minutes");old_end=obj.get("end_time_in_minutes")
                        new_clock=parse_single_time(tail)
                        if new_clock is not None:values["start_time_in_minutes"]=day*1440+new_clock
                        elif old_start is not None:values["start_time_in_minutes"]=day*1440+old_start%1440
                        if old_end is not None:
                            values["end_time_in_minutes"]=values.get("start_time_in_minutes",day*1440+old_end%1440)+(old_end-old_start if old_start is not None else 0)
                    else:
                        a,b=obj.get("start_time_in_minutes"),obj.get("end_time_in_minutes")
                        if a is None or b is None:raise Unclear("У события нет определённой длительности.")
                        duration=_explicit_duration(tail) or b-a
                        limits=_window(tail)
                        if limits:
                            lower,upper,exact=limits
                            if exact is not None:
                                if not lower<=exact or exact+duration>upper:raise Unclear("Начало не помещается в рабочее окно.")
                                lower,upper=exact,exact+duration
                            values=agent.planner_agent.choose_event_window(virtual,eid,day,duration,lower,upper)
                            planned=True
                        else:
                            interval=parse_time_range(tail)
                            start=interval[0] if interval else parse_single_time(tail)
                            if start is None:start=a%1440
                            if interval:duration=interval[1]-interval[0]
                            values=_time_fields(day,start,duration)
                    color=extract_color(tail)
                    if color:values["color"]=color
                op=CalendarOperation(action="update",item_type=kind,item_id=eid,values=values)
                virtual=[{**x,**values} if x["id"]==eid else x for x in virtual]
            operations.append(op)
            virtual=agent.task_agent.preview_operation_plan(sid,snapshot,[x.model_dump() for x in operations])[0]["events"]
        if not operations:return None
        return _commit(agent,sid,snapshot,operations,planned)
    except Inapplicable:
        if not has_compound:return None
        return agent._result("clarification_required","Не удалось безопасно разобрать все действия. Ничего не изменено.")
    except (ValueError,TypeError) as exc:
        # Keep established duplicate-title clarification workflow for a single move.
        if not has_compound and isinstance(exc,Unclear) and "несколько элементов" in str(exc) and "move" in action_types:
            return None
        return agent._result("clarification_required",str(exc)+" Ничего не изменено.")
