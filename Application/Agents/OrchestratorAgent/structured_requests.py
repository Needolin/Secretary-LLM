"""Conservative parsing of explicit named items; no writes while parsing.

The supported grammar is title -> weekday(s) -> time/duration. Other forms
are left to the existing normalizer or LLM, rather than dropping clauses.
"""
from datetime import date, timedelta
import re
from .normalization import (normalise_text, parse_time_range, parse_single_time,
                            parse_duration_minutes, extract_deadline_date, extract_color, extract_quoted_title)
from .compound_commands import _day_groups

_CREATE = r'(?:добавь|поставь|запланируй|создай|запиши)'

def title_case(title):
    title = title.strip(' ,.;:«»"')
    # Preserve the subject and dependent words when normalizing the object case.
    forms = {'тренировку':'Тренировка', 'встречу':'Встреча',
             'консультацию':'Консультация', 'контрольную':'Контрольная',
             'пробежку':'Пробежка', 'лекцию':'Лекция', 'презентацию':'Презентация',
             'курсовой':'Курсовая', 'лабораторной':'Лабораторная'}
    if title == 'курсовой':
        return 'Курсовая работа'
    if title == 'лабораторной работе':
        return 'Лабораторная работа'
    words = title.split(maxsplit=1)
    if not words:
        return ''
    return forms.get(words[0].lower(), words[0][:1].upper()+words[0][1:]) + (' '+words[1] if len(words)>1 else '')


def named_clauses(command):
    """Split by weekday groups; the text BEFORE each group owns its title.

    Return None on an unsupported clause. Never interpret a move as a create.
    """
    text = normalise_text(command).strip()
    if not re.match(_CREATE+r'\b', text) or 'уточнение пользователя:' in text:
        return None
    if re.search(r'\b(?:цвет\w*|раз\w* в неделю|кажд\w* неделю|повтор\w*|сколько|перенеси|удали|дедлайн\w*|задач\w*)\b', text):
        return None
    groups = _day_groups(text)
    if not groups:
        return None
    # Locate each time range independently, before the next named weekday group.
    records = []
    cursor = 0
    for i, group in enumerate(groups):
        begin, day_end = group[0][0], group[-1][1]
        following = groups[i+1][0][0] if i+1 < len(groups) else len(text)
        prefix = text[cursor:begin].strip(' ,.;')
        prefix = re.sub(r'^(?:и\s+|а\s+|еще\s+)*', '', prefix)
        prefix = re.sub(r'^'+_CREATE+r'\s+(?:мне\s+)?', '', prefix)
        prefix = re.sub(r'\s+(?:на|в|во|по)$', '', prefix).strip()
        if not prefix or re.match(r'^(?:один|одна|два|две|три|четыре|пять|шесть|семь|пару)\b',prefix) or prefix.startswith(('событие ', 'мероприятие ')) or prefix in ('событие','мероприятие'):
            return None
        if re.search(r'\b(?:и|или|сделай|потом)\b', prefix) or re.search(r'\d|[?!]',prefix):
            return None
        tail = text[day_end:following]
        clock_range = re.match(r'\s+с\s*\d{1,2}(?::\d{2})?\s*(?:до|[-–—])\s*\d{1,2}(?::\d{2})?(?!\d)', tail)
        clock = re.match(r'\s+в\s+\d{1,2}(?::\d{2})?(?!\d)(?:\s+на\s+(?:\d+(?:[.,]\d+)?\s*(?:час(?:а|ов)?|минут\w*)|полтора часа|полчаса|два часа|три часа|час))?', tail)
        matched = clock_range or clock
        if not matched:
            return None
        interval = parse_time_range(matched.group())
        if interval is None and clock_range:
            raise ValueError('Некорректный интервал времени. Ничего не сохранено.')
        if interval is None:
            start = parse_single_time(matched.group())
            if start is None:
                return None
            interval = (start, start+parse_duration_minutes(matched.group()))
        start, end = interval
        if not 0 <= start < end <= 1440:
            raise ValueError('Некорректный интервал времени. Ничего не сохранено.')
        for day in sorted({d[2] for d in group}):
            records.append(event_record(title_case(prefix), day, start, end))
        cursor = day_end+matched.end()
    remainder = text[cursor:].strip(' ,.;')
    if remainder and not re.fullmatch(r'если есть (?:пересечени\w*|конфликт\w*)[^.?!]*', remainder):
        return None
    return records


def event_record(title, day, start, end):
    return {'title':title, 'description':'', 'day_index':day,
            'start_time_in_minutes':day*1440+start, 'end_time_in_minutes':day*1440+end}


def deadline_clauses(command, now):
    text = normalise_text(command).strip()
    if not re.match(_CREATE+r'\s+(?:мне\s+)?дедлайн\w*\s+', text):
        return None
    groups = _day_groups(text)
    if len(groups) < 2:
        return None
    tasks=[]; cursor=0
    for i,group in enumerate(groups):
        if len(group)!=1:
            return None
        a,b,day=group[0]
        prefix=text[cursor:a].strip(' ,.;')
        prefix=re.sub(r'^(?:и\s+|а\s+|еще\s+)*','',prefix)
        prefix=re.sub(r'^'+_CREATE+r'\s+(?:мне\s+)?','',prefix)
        prefix=re.sub(r'^дедлайн\w*\s+','',prefix)
        prefix=re.sub(r'^по\s+','',prefix)
        prefix=re.sub(r'\s+(?:на|к|до|в)$','',prefix).strip()
        if not prefix or re.search(r'\b(?:и|или|цвет\w*)\b|\d',prefix):
            return None
        tail=text[b:groups[i+1][0][0] if i+1<len(groups) else len(text)]
        m=re.match(r'\s+в\s+\d{1,2}(?::\d{2})?',tail)
        clock=parse_single_time(m.group()) if m else None
        date=extract_deadline_date(text[a:b]+(m.group() if m else ''),now)
        task={'title':title_case(prefix),'deadline':date.isoformat(),'day_index':day}
        if clock is not None:
            task['start_time_in_minutes']=day*1440+clock
        tasks.append(task)
        cursor=b+(m.end() if m else 0)
    if text[cursor:].strip(' ,.;'):
        return None
    return tasks


def title_matches(title, reference):
    """Match all meaningful title words, not just one common word."""
    def stems(text):
        suffixes=('иями','ями','ами','ого','ему','ому','ыми','ими','ой','ая','яя','ое','ее','ый','ий','ую','юю','ом','ем','ов','ев','ей','а','я','ы','и','у','ю','е','о','ь')
        result=set()
        for word in re.findall(r'[а-яa-z0-9]+',normalise_text(text)):
            if len(word)<3: continue
            for suffix in suffixes:
                if word.endswith(suffix) and len(word)-len(suffix)>=3:
                    word=word[:-len(suffix)]; break
            result.add(word)
        return result
    target=stems(title)
    return bool(target and target.issubset(stems(reference))) or normalise_text(title)==normalise_text(reference.strip())


def day_first_event(text):
    """Explicit date-first one-off event, not a series or a deadline."""
    if re.search(r'\b(?:дедлайн|сдать|срок|задач\w*|перенеси|удали|цвет\w*)\b',text):
        return None
    if not re.match(r'(?:(?:еще|добавь|поставь|запиши|запланируй)\s+)*(?:на этой неделе\s+)?(?:в|во|на)\s+',text):
        return None
    groups=_day_groups(text)
    if len(groups)!=1 or len(groups[0])!=1:
        return None
    a,b,day=groups[0][0]
    if not re.fullmatch(r'(?:(?:еще|добавь|поставь|запиши|запланируй)\s+)*(?:на этой неделе\s+)?(?:в|во|на)\s+(?:(?:этот|эту|это|следующий|следующую)\s+)?',text[:a]):
        return None
    tail=text[b:].strip(' ,.;:')
    pattern=r'(?:(?:начиная\s+)?с\s*\d{1,2}(?::\d{2})?\s*(?:до|[-–—])\s*\d{1,2}(?::\d{2})?(?!\d))'
    m=re.search(pattern,tail)
    if not m: return None
    before=tail[:m.start()].strip(' ,.;:—'); after=tail[m.end():].strip(' ,.;:—')
    if before and after: return None
    label=before or after
    label=re.sub(r'^я пойду\s+в\s+', 'поход в ', label)
    label=re.sub(r'^(?:у меня|я буду|я пойду|будет)\s+','',label)
    label=re.sub(r'^в\s+','',label)
    if not label or re.search(r'[?!]|\b(?:и|или|потом)\b',label): return None
    interval=parse_time_range(m.group())
    if interval is None: raise ValueError('Некорректный интервал времени. Ничего не сохранено.')
    return event_record(title_case(label),day,*interval)


def is_unhandled_compound_create(command):
    """Never send independent, unparsed creation clauses to a single-intent writer."""
    text=normalise_text(command).strip()
    if not re.match(_CREATE+r'\b', text) or 'уточнение пользователя:' in text:
        return False
    groups=_day_groups(text)
    if len(groups)<2:
        return False
    return bool(re.search(r'\bдедлайн\w*\b', text) or parse_time_range(text) is not None
                or len(re.findall(_CREATE+r'\b',text))>1)


def dispatch_structured(agent, command, sid, schedule):
    """Dispatch complete, explicit requests before single-intent LLM parsing.

    All persistence goes through TaskAgent; planning and overlap checks remain
    independent. Unsupported syntax returns None to the existing LLM route.
    """
    if sid is None or schedule.get('period','Week') != 'Week':
        return None
    text = normalise_text(command).strip()
    now = agent._local_now()
    def result(status, message, intent, agents, **extra):
        return {'status':status,'success':status=='ok','message':message,
                'intent':{'intent':intent},'agents_called':agents,**extra}
    def read():
        return agent.task_agent.run_with_llm({'action':'get','schedule_id':sid,'item_type':'all'},command=command)
    def batch(events, tasks=None, recurring=None):
        return agent._execute_event_batch(events=events,command=command,schedule_id=sid,
            schedule_meta=schedule, intent={'intent':'create_multiple_events' if len(events)>1 else 'create_event',
                'title':events[0]['title'], 'count':len(events)},tasks=tasks,replace_title=recurring)
    def slot_plan(items, days, duration, lower=540, upper=1320, count=1, before=None, not_before_today=False):
        return agent.planner_agent.run_with_llm({'intent':'find_free_slots','schedule':{'period':'Week'},
            'items':items,'slot_request':{'days':days,'duration':duration,'start':lower,'end':upper,
                                         'count':count,'before_title':before,
                                         'lower_by_day':{str(now.weekday()):now.hour*60+now.minute} if not_before_today else {}}},command=command)
    def slot_label(slot):
        a=slot['start_time_in_minutes']%1440; b=slot['end_time_in_minutes']-slot['day_index']*1440
        return f"{agent.WEEKDAYS[slot['day_index']]} {a//60:02d}:{a%60:02d}–{b//60:02d}:{b%60:02d}"
    def failure(r):
        return result('error',r.get('message','Не удалось прочитать расписание.'),'clarify',['TaskAgent'])
    try:
        deadlines=deadline_clauses(command,now)
        if deadlines:
            written=agent.task_agent.run_with_llm({'action':'create_tasks','schedule_id':sid,'tasks':deadlines},command=command)
            if not written.get('success'):
                return failure(written)
            return result('ok','Добавил дедлайны: '+ '; '.join(f"«{t['title']}» — {t['deadline']}" for t in written['tasks'])+'.',
                          'create_multiple_tasks',['TaskAgent'],task_result=written)
        events=named_clauses(command)
        if events:
            return batch(events)
        dated=day_first_event(text)
        if dated:
            return batch([dated])
    except ValueError as exc:
        return agent._result('clarification_required',str(exc))

    # Informal deadline without the word "дедлайн": a named deliverable must be submitted.
    implicit=re.match(r'(?:(?:ладно|забей|отмена|еще)[.! ,]+)*(?:в|на)\s+(?:(?:эту|этот|это)\s+)?(.+?)\s+(.+?)\s+(?:нужно|надо)\s+сдать(?:\s+в\s+(\d{1,2}(?::\d{2})?))?[.!]?$',text)
    if implicit:
        due=extract_deadline_date(text,now); groups=_day_groups(text)
        if due and len(groups)==1 and len(groups[0])==1:
            # Split the prefix from the deliverable using the actual matched weekday.
            label=text[groups[0][0][1]:].split(' нужно сдать')[0].split(' надо сдать')[0].strip()
            if label:
                payload={'action':'create','schedule_id':sid,'title':'Сдать '+label,'deadline':due.isoformat(),'day_index':due.weekday()}
                clock=parse_single_time(text)
                if clock is not None: payload['start_time_in_minutes']=due.weekday()*1440+clock
                written=agent.task_agent.run_with_llm(payload,command=command)
                if not written.get('success'): return failure(written)
                return result('ok',f"Добавил дедлайн «{payload['title']}» — {due.isoformat()}"+(f" в {clock//60:02d}:{clock%60:02d}" if clock is not None else '')+'.','create_task',['TaskAgent'],task_result=written)

    # Explicit named deadline transfer: choose target date separately from source.
    move=re.match(r'(?:перенеси|перемести|сдвинь)\s+дедлайн\s+(?:по\s+)?(.+?)\s+с\s+(.+?)\s+на\s+(.+?)[.!]?$',text)
    if move:
        r=read()
        if not r.get('success'): return failure(r)
        matches=[t for t in r['tasks'] if title_matches(t['title'],move[1])]
        source_groups=_day_groups(move[2])
        if source_groups:
            d=source_groups[0][0][2]
            matches=[t for t in matches if t.get('day_index')==d or (t.get('deadline') and date.fromisoformat(t['deadline']).weekday()==d)]
        if len(matches)!=1:
            return agent._result('clarification_required','Уточните название дедлайна: найдено '+str(len(matches))+' совпадений.')
        t=matches[0]; due=extract_deadline_date(move[3],now)
        if due is None: return agent._result('clarification_required','Укажите новую дату дедлайна.')
        # A move from Sunday to next Monday is the Monday after that Sunday.
        if 'следующ' in move[3] and t.get('deadline'):
            old=date.fromisoformat(t['deadline'])
            if due<=old: due=old+timedelta(days=(due.weekday()-old.weekday())%7 or 7)
        changes={'deadline':due.isoformat(),'day_index':due.weekday()}
        if t.get('start_time_in_minutes') is not None:
            changes['start_time_in_minutes']=due.weekday()*1440+t['start_time_in_minutes']%1440
        if t.get('end_time_in_minutes') is not None:
            changes['end_time_in_minutes']=due.weekday()*1440+((t['end_time_in_minutes']-1)%1440+1)
        return agent._execute_task_update(schedule_id=sid,command=command,request={'task_id':t['id'],'old_title':t['title'],'changes':changes})

    # Named event deletion, with type and ambiguity guards. The command itself
    # is authorization; the existing separate task-deletion confirmation stays.
    delete=re.match(r'удали\s+(?!все\b|дедлайн\w*\b|задач\w*\b|событи\w*\b)(.+?)(?:,|[.!]|$)',text)
    if delete and not re.search(r'\b(?:все|всех|и|или)\b',delete[1]):
        r=read()
        if not r.get('success'): return failure(r)
        matches=[e for e in r['events'] if title_matches(e['title'],delete[1])]
        ds=_day_groups(delete[1])
        if ds and matches:
            matches=[e for e in matches if e.get('day_index') in {d[2] for g in ds for d in g}]
        if matches:
            if len(matches)!=1: return agent._result('clarification_required','Найдено несколько событий. Укажите точное название и день или ID.')
            e=matches[0]
            w=agent.task_agent.run_with_llm({'action':'delete_event','schedule_id':sid,'event_id':e['id']},command=command)
            return result('ok' if w.get('success') else 'error',f"Удалил «{e['title']}»." if w.get('success') else w.get('message','Ошибка удаления.'),'delete_event',['TaskAgent'],task_result=w)

    # Preparation and its associated appointment are independent records.
    prep=re.search(r'подготовиться к\s+(.+?)[.!]\s*выдели\s+на подготовку\s+(.+?)[.!]\s*(?:саму|сам|само)\s+(.+)',text)
    if prep:
        days=_day_groups(prep[2]); appointment_days=_day_groups(prep[3]); start=parse_single_time(prep[3]); duration=parse_duration_minutes(prep[2])
        if len(days)==1 and len(appointment_days)==1 and start is not None:
            r=read()
            if not r.get('success'): return failure(r)
            subject=prep[1]; label=re.sub(r'^контрольной\b','Контрольная',subject,flags=re.I)
            if label==subject: label=title_case(subject)
            appointment=event_record(label,appointment_days[0][0][2],start,start+60)
            lower,upper=(1080,1320) if 'вечер' in prep[2] else (540,1320)
            plan=slot_plan([*r['items'],appointment],[days[0][0][2]],duration,lower,upper)
            if plan.get('status')!='ok': return result('clarification_required','Не нашёл свободное окно для подготовки. Ничего не добавлено.','clarify',['TaskAgent','PlannerAgent'],planner_result=plan)
            p=plan['slots'][0]; p={**p,'title':'Подготовка к '+subject,'description':''}
            output=batch([p,appointment]); output['message']+=' Для контрольной без указанной длительности использован 1 час.' if output.get('success') else ''
            output['agents_called']=['TaskAgent','PlannerAgent',*output.get('agents_called',[])]; return output

    # Search only; reserving a suggested slot requires an explicit scheduling request.
    if re.match(r'найди\s+',text) and re.search(r'свободн\w*\s+(?:двухчасов\w*\s+)?(?:окно|время|интервал)',text):
        r=read()
        if not r.get('success'): return failure(r)
        duration=120 if 'двухчасов' in text else parse_duration_minutes(text)
        groups=_day_groups(text)
        days=sorted({d[2] for g in groups for d in g}) or (list(range(3,7)) if 'второй половине недели' in text else list(range(7)))
        plan=slot_plan(r['items'],days,duration)
        if plan.get('status')!='ok': return result('clarification_required','Свободного окна нужной длительности не найдено.','find_free_slots',['TaskAgent','PlannerAgent'],planner_result=plan)
        return result('ok','Свободное окно: '+slot_label(plan['slots'][0])+f' ({duration} мин). Расписание не изменено; это предложение.', 'find_free_slots',['TaskAgent','PlannerAgent'],planner_result=plan)

    # A deadline plus a requested amount of work: save both the date marker
    # and a separate timed event in one atomic DB operation.
    work=re.match(r'(?:мне\s+)?нужно\s+(?:закончить|сделать|подготовить|сдать)\s+(.+?)\s+(?:к|до)\s+([^.!?]+)[.!?]\s*выдели\s+(.+)',text)
    if work and ('выбери' in work[3] or 'подходящее время' in work[3]):
        due=extract_deadline_date(work[2],now); duration=parse_duration_minutes(work[3])
        if due:
            r=read()
            if not r.get('success'): return failure(r)
            # "к пятнице" means before Friday. A weekly schedule is a template;
            # select a day before the due day, not the day after it.
            days=list(range(now.weekday(),due.weekday())) if (due-now.date()).days<7-now.weekday() else list(range(now.weekday(),7))
            if not days: return agent._result('clarification_required','До срока не осталось дней для работы; уточните, можно ли работать в день дедлайна.')
            plan=slot_plan(r['items'],days,duration,not_before_today=True)
            if plan.get('status')!='ok': return result('clarification_required','До дедлайна нет подходящего окна. Ничего не добавлено.','clarify',['TaskAgent','PlannerAgent'],planner_result=plan)
            title=title_case(work[1]); event={**plan['slots'][0],'title':'Работа: '+title,'description':'Подготовка до дедлайна'}
            output=batch([event],[{'title':title,'deadline':due.isoformat(),'day_index':due.weekday()}]); output['agents_called']=['TaskAgent','PlannerAgent',*output.get('agents_called',[])]; return output

    # Analysis is never a request to move records.
    if re.search(r'загруженн\w*\s+дн|загружен\w*\s+дн|нагрузк\w*\s+по\s+дням',text) and re.search(r'посмотри|проанализируй|нет ли|оцени',text):
        r=read()
        if not r.get('success'): return failure(r)
        plan=agent.planner_agent.run_with_llm({'intent':'check_load','schedule':{'period':'Week'},'items':r['items'], 'workday_start_minutes':0,'workday_end_minutes':1440},command=command)
        rows=plan.get('load',[])
        if not rows: return failure(plan)
        most=max(rows,key=lambda x:x['busy_minutes']); least=min(rows,key=lambda x:x['busy_minutes']);
        summary='; '.join(f"{agent.WEEKDAYS[x['day_index']]} — {x['busy_minutes']//60} ч {x['busy_minutes']%60:02d} мин" for x in rows)
        # Threshold uses scheduled hours, not a medical or productivity judgment.
        message='Загрузка по дням: '+summary+'. '
        message+=f"Максимум — {agent.WEEKDAYS[most['day_index']]}. "
        message+=('Есть дни с 6 и более часами запланированных дел. ' if most['busy_minutes']>=360 else 'По критерию 6 часов запланированных дел явно перегруженных дней нет. ')
        message+=f"Гибкие дела можно перенести на {agent.WEEKDAYS[least['day_index']]} после проверки свободного времени. Фиксированные встречи и дедлайны не менял."
        if plan.get('invalid_items'): message+=' Есть записи с некорректными интервалами; оценка неполная.'
        return result('ok',message,'check_load',['TaskAgent','PlannerAgent'],planner_result=plan)

    # Flexible morning exercise: choose free days/times instead of creating a
    # fixed conflicting interval. Only activated for clear flexible requests.
    if re.match(r'почему\s+не\s+ранн\w*\s+утром',text):
        r=read()
        if not r.get('success'): return failure(r)
        sports=[e for e in r['events'] if re.search(r'спорт|трениров',normalise_text(e['title']))]
        if sports:
            return result('ok','Сейчас тренировки: '+ '; '.join(slot_label(e) for e in sports)+'. Ранним утром считаю период с 06:00. Расписание не изменено.','list_schedule',['TaskAgent'])
    frequency=re.search(r'\b(\d+|два|две|три|четыре|пять)\s+раз\w*\s+в\s+недел',text)
    morning=re.search(r'утром|с утра|раннего утра|ранним утром|рано утром',text)
    if ('спорт' in text or 'трениров' in text) and morning and (frequency or 'до доктора' in text) and not re.search(r'перенеси|удали|почему',text) and parse_time_range(text) is None and parse_single_time(text) is None:
        groups=_day_groups(text); days=sorted({d[2] for g in groups for d in g})
        count=({'два':2,'две':2,'три':3,'четыре':4,'пять':5}.get(frequency[1]) or int(frequency[1])) if frequency else len(days)
        if not count:
            return agent._result('clarification_required','В какие дни недели запланировать ранние тренировки?')
        if not 1<=count<=7 or days and len(days)!=count:
            return agent._result('clarification_required','Укажите подходящее число разных дней.')
        r=read()
        if not r.get('success'): return failure(r)
        title='Спорт' if 'спорт' in text else 'Тренировка'
        occupied=[e for e in r['items'] if not (e.get('type')=='event' and e.get('title')==title and 'повторяется каждую неделю' in e.get('description','').casefold())]
        candidate_days=days or list(dict.fromkeys([(i*7)//count for i in range(count)]+list(range(7))))
        early='раннего утра' in text or 'ранним утром' in text or 'рано утром' in text
        duration=parse_duration_minutes(text)
        plan=slot_plan(occupied,candidate_days,duration,360 if early else 480,720,count,'доктор' if 'до доктора' in text else None)
        if plan.get('status')!='ok': return result('clarification_required','Не нашёл нужное число свободных утренних интервалов. Уточните дни или длительность.','clarify',['TaskAgent','PlannerAgent'],planner_result=plan)
        events=[{**slot,'title':title,'description':'Повторяется каждую неделю'} for slot in plan['slots']]
        output=batch(events,recurring=title); output['agents_called']=['TaskAgent','PlannerAgent',*output.get('agents_called',[])]; return output
    return None
