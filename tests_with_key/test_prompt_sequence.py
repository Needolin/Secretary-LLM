"""Stateful acceptance tests for the supplied secretary prompts and chat regressions.

Offline by default. To use real Cloud.ru calls, execute run_prompt_sequence.py --live.
The test uses temporary files; it never touches the user's actual schedule.
"""
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from Application.Agents.OrchestratorAgent.Agent import OrchestratorAgent
from Application.Agents.TaskAgent.Agent import TaskAgent
from Application.Agents.ConflictAgent.Agent import ConflictAgent
from Application.Agents.PlannerAgent.Agent import PlannerAgent
from Application.Agents.common.observability import trace_scope, trace_event
from Application.Database import database, agent_memory
from tests_with_key.run_live_adversarial import _process_turn

FIXTURE=Path(__file__).parent/'fixtures'/'prompty_dlya_sekretarya.txt'
NOW=datetime(2026,12,14,19,0)

class SecretaryPromptSequenceTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        for obj,key,value in [(database,'SCHEDULES_FILE',self.root/'schedules.json'),
                              (agent_memory,'MEMORY_DB_FILE',self.root/'memory.sqlite3'),
                              (OrchestratorAgent,'_local_now',lambda self: NOW)]:
            patcher=patch.object(obj,key,value); patcher.start(); self.addCleanup(patcher.stop)
        self.sid=database.create_schedule('Test','Week')['id']
        self.agent=OrchestratorAgent(enable_agent_llms=os.getenv('SECRETARY_PROMPT_LIVE')=='1')
        self.history=[]
        self.transcript=[]
        self.validated_prompts=[]
    def tearDown(self):
        # Persist partial live results even if an assertion stops the sequence early.
        # A prompt is counted only after all of its deterministic state assertions pass.
        report=os.getenv('SECRETARY_PROMPT_REPORT')
        if report:
            total=12
            passed=len(self.validated_prompts)
            payload={
                'mode':'live_requested' if getattr(self, 'agent', None) and self.agent.enable_agent_llms else 'offline',
                'passed':passed == total,
                'prompt_passed':passed,
                'prompt_total':total,
                'validated_prompt_indices':self.validated_prompts,
                'turns':self.transcript,
            }
            Path(report).parent.mkdir(parents=True,exist_ok=True)
            Path(report).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    def ask(self,command,status='ok',delta=None):
        before=self.snapshot()
        r,c,self.history=_process_turn(agent=self.agent,database=database,agent_memory=agent_memory,
            schedule_id=self.sid,chat_id=1,command=command,history=self.history,
            trace_scope=trace_scope,trace_event=trace_event,trace_source='prompt_sequence')
        self.transcript.append({'command':command,'status':r.get('status'),'changed':c,'message':r.get('message')})
        self.assertEqual(r.get('status'),status,r)
        if delta is not None: self.assertEqual(c,delta,r)
        if delta==0: self.assertEqual(before,self.snapshot(),r)
        return r
    def snapshot(self): return database.get_schedule_items(self.sid,'all')
    def events(self): return database.get_schedule_items(self.sid,'event')
    def tasks(self): return database.get_schedule_items(self.sid,'task')
    def event(self,title,day,start,end):
        matches=[e for e in self.events() if e['title']==title and e['day_index']==day]
        self.assertEqual(len(matches),1,matches)
        e=matches[0]; self.assertEqual((e['start_time_in_minutes'],e['end_time_in_minutes']),(day*1440+start,day*1440+end))
        return e
    def task(self,title,deadline):
        matches=[t for t in self.tasks() if t['title']==title]
        self.assertEqual(len(matches),1,matches); self.assertEqual(matches[0]['deadline'],deadline)
        return matches[0]
    def test_supplied_12_prompts_in_one_chat(self):
        prompts=[s for s in FIXTURE.read_text(encoding='utf-8').splitlines() if s.strip() and not s.startswith('#')][1:]
        self.assertEqual(len(prompts),12)
        self.ask(prompts[0],delta=3)
        self.event('Пары по математике',0,600,690); self.event('Пары по математике',2,600,690)
        training=self.event('Тренировка',0,1080,1170)
        self.validated_prompts.append(1)

        self.ask(prompts[1],delta=2); self.task('Курсовая работа','2026-12-18'); lab=self.task('Лабораторная работа','2026-12-20')
        self.validated_prompts.append(2)

        self.ask(prompts[2],delta=1); self.event('Встреча с одногруппниками',3,900,960)
        self.validated_prompts.append(3)

        self.ask(prompts[3],delta=2)
        self.event('Подготовка к контрольной по линейной алгебре',2,1080,1200)
        self.event('Контрольная по линейной алгебре',4,600,660)
        self.validated_prompts.append(4)

        self.ask(prompts[4],delta=1); moved=self.event('Тренировка',1,1080,1170)
        self.assertEqual((moved['id'],moved['color']),(training['id'],training['color']))
        self.validated_prompts.append(5)

        self.ask(prompts[5],delta=1); self.assertFalse(any('одногруппниками' in e['title'] for e in self.events()))
        self.validated_prompts.append(6)

        self.ask(prompts[6],delta=2); self.event('Консультация с преподавателем',4,720,750); self.event('Поход в магазин',5,660,720)
        self.validated_prompts.append(7)

        conflict=self.ask(prompts[7],status='error',delta=0)
        self.assertIn('пересекается',conflict['message']); self.assertIn('математике',conflict['message'])
        self.validated_prompts.append(8)

        free=self.ask(prompts[8],delta=0)['planner_result']['slots'][0]
        self.assertIn(free['day_index'],range(3,7)); self.assertEqual(free['end_time_in_minutes']-free['start_time_in_minutes'],120)
        self.assertFalse(any(free['start_time_in_minutes']<e['end_time_in_minutes'] and e['start_time_in_minutes']<free['end_time_in_minutes'] for e in self.events()))
        self.validated_prompts.append(9)

        work=self.ask(prompts[9],delta=2); self.task('Презентация','2026-12-18')
        self.assertIn('2026-12-18',work['message'])
        block=next(e for e in self.events() if e['title']=='Работа: Презентация')
        self.assertLess(block['day_index'],4); self.assertGreaterEqual(block['start_time_in_minutes'],19*60)
        self.assertEqual(block['end_time_in_minutes']-block['start_time_in_minutes'],120)
        self.validated_prompts.append(10)

        self.ask(prompts[10],delta=1); self.assertEqual(self.task('Лабораторная работа','2026-12-21')['id'],lab['id'])
        self.validated_prompts.append(11)

        analysis=self.ask(prompts[11],delta=0)
        self.assertIn('Загрузка по дням',analysis['message']); self.assertEqual(len(analysis['planner_result']['load']),7)
        self.assertEqual(len(self.events()),8); self.assertEqual(len(self.tasks()),3)
        self.validated_prompts.append(12)
    def test_early_morning_preference_and_followup(self):
        database.add_event(self.sid,{'title':'Доктор','day_index':2,'start_time_in_minutes':2*1440+480,'end_time_in_minutes':2*1440+600})
        self.ask('Хочу начать заниматься спортом, три раза в неделю. Удобно утром',delta=3)
        self.assertTrue(all(480 <= e['start_time_in_minutes']%1440 < 720 for e in self.events() if e['title']=='Спорт'))
        self.ask('могу заниматься спортом с раннего утра до доктора',status='clarification_required',delta=0)
        self.ask('пн/ср\\сб',delta=3)
        for day in (0,2,5): self.event('Спорт',day,360,420)
        self.ask('почему не ранним утром?',delta=0)
    def test_timed_deadline_does_not_block_unrelated_events(self):
        self.ask('ладно забей. В эту субботу проект нужно сдать в 12:20',delta=1)
        t=self.task('Сдать проект','2026-12-19')
        self.assertEqual(t['start_time_in_minutes'],5*1440+740); self.assertNotIn('end_time_in_minutes',t)
        self.ask('еще на этой неделе в четверг начиная с 18 до 22 я пойду в кино',delta=1)
        self.event('Поход в кино',3,1080,1320)
        self.ask('в этот четверг с 18 до 22 у меня поход в кино',delta=0)
        self.ask('добавь во вторник преподавание в мат кружке с 18:00 до 20:00',delta=1)
        self.event('Преподавание в мат кружке',1,1080,1200)
        review=ConflictAgent(enable_llm=False).run({'schedule':{'period':'Week'},'items':self.snapshot()})
        self.assertTrue(review['is_valid'],review)
        plan=PlannerAgent(enable_llm=False).run({'intent':'check_load','schedule':{'period':'Week'},'items':self.snapshot()})
        self.assertEqual(plan['invalid_items'],[])
    def test_compound_paraphrases_and_no_partial_write(self):
        self.ask('Добавь мне пары по математике на понедельник и среду с 10:00 до 11:30, а ещё тренировку в понедельник с 18:00 до 19:30.',delta=3)
        self.ask('Добавь лекцию в пятницу с 9:00 до 10:00 и консультацию в среду с 10:00 до 11:00.',status='error',delta=0)
        self.ask('Добавь дедлайн по физике на четверг и по истории на субботу.',delta=2)
        self.task('Физике','2026-12-17'); self.task('Истории','2026-12-19')
    def test_incomplete_compound_is_not_reduced_to_one_intent(self):
        self.ask('Добавь лекцию в понедельник с 10:00 до 11:00 и консультацию в среду вечером.',status='clarification_required',delta=0)

    def test_mixed_batch_validation_is_atomic(self):
        t=TaskAgent(enable_llm=False)
        response=t.run({'action':'create_items','schedule_id':self.sid,'events':[{'title':'Работа','day_index':1,'start_time_in_minutes':2000,'end_time_in_minutes':2120}], 'tasks':[{'title':'Проект','deadline':'bad'}]})
        self.assertFalse(response['success']); self.assertEqual(self.snapshot(),[])
    def test_typed_delete_rejects_deadline_id(self):
        task=database.create_task(self.sid,{'title':'Встреча','deadline':'2026-12-18'})
        response=TaskAgent(enable_llm=False).run({'action':'delete_event','schedule_id':self.sid,'event_id':task['id']})
        self.assertFalse(response['success']); self.assertEqual(len(self.tasks()),1)

if __name__=='__main__': unittest.main()
