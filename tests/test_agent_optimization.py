from __future__ import annotations

import os
import tempfile
import unittest
import types
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError
from Application.Agents.OrchestratorAgent.Agent import OrchestratorAgent
from Application.Agents.TaskAgent.Agent import TaskAgent, ApprovedOperationArgs
from Application.Database import database


class ReadOnlyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(patch.stopall)
        patch.object(database, 'SCHEDULES_FILE', Path(self.temp.name) / 'schedules.json').start()
        database.ensure_data_file()
        self.schedule_id = database.create_schedule('Test', 'Week')['id']
        database.add_event(self.schedule_id, {'title': 'Учёба', 'day_index': 0,
                           'start_time_in_minutes': 600, 'end_time_in_minutes': 690, 'color': '#4ADE80'})
        database.add_event(self.schedule_id, {'title': 'Доктор', 'day_index': 1,
                           'start_time_in_minutes': 2100, 'end_time_in_minutes': 2160, 'color': '#FB923C'})
        database.create_task(self.schedule_id, {'title': 'Сдать отчёт', 'color': '#FB7185'})
        self.agent = OrchestratorAgent(enable_agent_llms=False)

    def ask(self, command, memory=None):
        schedule = database.get_schedule(self.schedule_id)
        result = self.agent.run({'command': command, 'schedule_id': self.schedule_id,
                                 'schedule': schedule, 'memory_context': memory or {}})
        self.assertEqual(database.get_schedule(self.schedule_id), schedule)
        self.assertEqual(result['status'], 'ok')
        return result['message']

    def test_counts_with_word_seichas(self):
        self.assertIn('2', self.ask('Сколько всего событий сейчас в расписании?'))
        self.assertIn('1', self.ask('Сколько дедлайнов сейчас?'))

    def test_read_attributes_and_day(self):
        self.assertIn('90 мин', self.ask('Сколько длится учёба?'))
        self.assertIn('Мятный', self.ask('Какого цвета учёба?'))
        self.assertIn('Доктор', self.ask('Покажи вторник.'))
        self.assertIn('5', self.ask('Сколько свободных дней осталось?'))

    def test_read_does_not_resume_pending_write(self):
        memory = {'working_state': {'original_command': 'Перенеси учёбу на воскресенье вечером',
                  'pending_action': {'kind': 'move_event', 'event_id': 1, 'target_day_index': 6}}}
        self.assertIn('2', self.ask('Сколько событий в расписании?', memory))


class CompactToolTests(unittest.TestCase):
    def test_schema_rejects_rewritten_fields(self):
        with self.assertRaises(ValidationError):
            ApprovedOperationArgs.model_validate({'execute': True, 'event_id': 7})
        with self.assertRaises(ValidationError):
            ApprovedOperationArgs.model_validate({'execute': False})

    def test_compact_tool_executes_bound_payload_only_once(self):
        import sys
        package = types.ModuleType('langchain_core')
        package.__path__ = []
        module = types.ModuleType('langchain_core.tools')
        class FakeTool:
            @staticmethod
            def from_function(**kwargs):
                return types.SimpleNamespace(**kwargs)
        module.StructuredTool = FakeTool
        agent = TaskAgent(enable_llm=True)
        approved = {'action': 'update_events', 'schedule_id': 7, 'event_ids': [1, 2], 'color': '#4ADE80'}
        canonical = {'success': True}
        def fake_harness(**kwargs):
            self.assertIs(kwargs['args_schema'], ApprovedOperationArgs)
            kwargs['tool'].func(execute=True)
            # Simulate an exception after the operation has completed.
            raise RuntimeError('post-execution failure')
        with patch.dict(sys.modules, {'langchain_core': package, 'langchain_core.tools': module}), \
             patch.dict(os.environ, {'SECRETARY_TASK_TOOL_MODE': 'compact'}), \
             patch.object(agent, '_get_llm', return_value=object()), \
             patch.object(agent, 'run', return_value=canonical) as execute, \
             patch('Application.Agents.TaskAgent.Agent.run_tool_once', side_effect=fake_harness):
            result = agent.run_with_llm(approved)
        self.assertTrue(result['success'])
        execute.assert_called_once_with(approved)


if __name__ == '__main__':
    unittest.main()
