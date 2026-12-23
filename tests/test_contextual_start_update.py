"""Regression cases for contextual event edits (without any paid inference)."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from Application.Database import database
from Application.Agents.OrchestratorAgent.Agent import OrchestratorAgent

class ContextualStartTests(TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        p=patch.object(database,'SCHEDULES_FILE',Path(self.temp.name)/'schedules.json')
        p.start();self.addCleanup(p.stop)
        self.sid=database.create_schedule('Test','Week')['id']
        self.agent=OrchestratorAgent(enable_agent_llms=False)
        self.history=[];self.episodes=[]
    def command(self,text):
        r=self.agent.run({'command':text,'schedule_id':self.sid,'schedule':database.get_schedule(self.sid),
                          'chat_history':self.history,'memory_context':{'recent_episodes':self.episodes,'schedule_id':self.sid}})
        self.episodes.append({'id':len(self.episodes)+1,'status':r['status'],'changed_count':int(r['status']=='ok'),'intent':r.get('intent') or {},'schedule_id':self.sid})
        self.history.extend([{'role':'user','content':text},{'role':'assistant','content':r['message']}])
        return r
    def add(self,title,day,start,end,color='#38BDF8'):
        return database.add_event(self.sid,{'title':title,'day_index':day,'start_time_in_minutes':day*1440+start,'end_time_in_minutes':day*1440+end,'color':color})
    def events(self):return database.get_schedule_items(self.sid,'event')
    def test_user_three_turns(self):
        self.assertEqual(self.command('Создай событие «Тренировка» в понедельник в 7:00 длительностью 2 часа')['status'],'ok')
        old=self.events()[0]
        self.assertEqual(self.command('перемести её на вторник')['status'],'ok')
        r=self.command('измени начало этой тренировки с 7 утра на 8 утра')
        self.assertEqual(r['status'],'ok',r)
        x=self.events()[0];self.assertEqual((x['start_time_in_minutes'],x['end_time_in_minutes']),(1920,2040))
        self.assertEqual((x['id'],x['color']),(old['id'],old['color']))
    def test_ambiguous_never_guesses(self):
        self.add('Репетиция',0,420,480);self.add('Репетиция',1,420,480)
        before=self.events();r=self.command('Измени начало репетиции с 7 утра на 8 утра')
        self.assertEqual(r['status'],'clarification_required');self.assertEqual(before,self.events())
        self.assertNotIn('ID',r['message'])
        self.assertEqual(self.command('Измени начало репетиции во вторник с 7 утра на 8 утра')['status'],'ok')
    def test_wrong_old_time_no_write(self):
        self.add('Семинар',2,540,600);old=self.events()
        self.assertEqual(self.command('Измени начало семинара с 7 утра на 8 утра')['status'],'clarification_required')
        self.assertEqual(old,self.events())
    def test_conflict_no_write(self):
        self.add('Семинар',2,540,600);self.add('Звонок',2,660,720);old=self.events()
        self.assertNotEqual(self.command('Поменяй время начала семинара с 9 утра на 11 утра')['status'],'ok')
        self.assertEqual(old,self.events())
    def test_named_target_not_title_of_other_event(self):
        self.add('Звонок',1,480,540)
        old=self.events()
        self.assertEqual(self.command('Измени начало консультации на 10 утра')['status'],'clarification_required')
        self.assertEqual(old,self.events())
    def test_invalid_time(self):
        self.add('Встреча',1,480,540)
        old=self.events()
        self.assertNotEqual(self.command('Измени начало встречи с 8 утра на 25:00')['status'],'ok')
        self.assertEqual(old,self.events())
