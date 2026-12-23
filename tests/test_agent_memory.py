from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Application.Database import agent_memory


class AgentMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_patch = patch.object(agent_memory, "MEMORY_DB_FILE", Path(self.temp_dir.name) / "memory.sqlite3")
        self.db_patch.start()
        self.scope_patch = patch.object(agent_memory, "_scope", return_value="test-user")
        self.scope_patch.start()

    def tearDown(self) -> None:
        self.scope_patch.stop()
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def test_working_state_survives_reopening_memory_store(self) -> None:
        agent_memory.save_working_state(11, {
            "original_command": "создай три тренировки",
            "missing_fields": ["days", "time"],
        })
        # Every API call opens a fresh SQLite connection, just like a process restart.
        loaded = agent_memory.get_working_state(11)
        self.assertEqual(loaded["original_command"], "создай три тренировки")
        self.assertEqual(loaded["missing_fields"], ["days", "time"])

    def test_new_chat_can_retrieve_preferences_and_episodes(self) -> None:
        agent_memory.record_interaction(
            chat_id=11,
            schedule_id=7,
            user_text="Мне удобнее ставить тренировки в районе обеда.",
            assistant_text="Сохранил предпочтение.",
            intent={"intent": "remember_preference"},
            status="ok",
        )
        agent_memory.record_interaction(
            chat_id=11,
            schedule_id=7,
            user_text="Добавь тренировку в среду с 12 до 13.",
            assistant_text="Добавил тренировку в среду.",
            intent={"intent": "create_event"},
            status="ok",
            changed_count=1,
        )
        context = agent_memory.build_context(22, 7, "тренировка в среду")
        self.assertTrue(any("обеда" in item["value"] for item in context["preferences"]))
        self.assertTrue(any("тренировку" in item["user"] for item in context["relevant_episodes"]))

    def test_working_memory_is_isolated_per_chat(self) -> None:
        agent_memory.save_working_state(11, {"original_command": "первый запрос"})
        agent_memory.save_working_state(12, {"original_command": "второй запрос"})
        self.assertEqual(agent_memory.get_working_state(11)["original_command"], "первый запрос")
        self.assertEqual(agent_memory.get_working_state(12)["original_command"], "второй запрос")

    def test_old_episodes_in_the_active_chat_are_not_evicted_by_other_chats(self) -> None:
        agent_memory.record_interaction(
            chat_id=11, schedule_id=7,
            user_text="Добавь особую лабораторную встречу в среду.",
            assistant_text="Добавил особую лабораторную встречу.",
            intent={"intent": "create_event", "title": "Лабораторная"},
            status="ok", changed_count=1,
        )
        for index in range(175):
            agent_memory.record_interaction(
                chat_id=100 + index, schedule_id=1000 + index,
                user_text=f"Обычная заметка номер {index}.",
                assistant_text="Сохранено.", intent={"intent": "unknown"}, status="ok",
            )
        context = agent_memory.build_context(11, 7, "особая лабораторная встреча")
        self.assertTrue(any("особую лабораторную" in item["user"] for item in context["relevant_episodes"]))
        episode = next(item for item in context["relevant_episodes"] if "особую лабораторную" in item["user"])
        self.assertEqual(episode["intent"]["title"], "Лабораторная")
        self.assertEqual(episode["changed_count"], 1)

        # A new chat on the same schedule must still receive its latest mutation,
        # even though it has fallen outside the global rolling window.
        cross_chat_context = agent_memory.build_context(22, 7, "перенеси это")
        latest = cross_chat_context["latest_schedule_mutation"]
        self.assertEqual(latest["intent"]["title"], "Лабораторная")
        self.assertEqual(latest["chat_id"], 11)

    def test_chat_summary_retains_more_than_five_previous_interactions(self) -> None:
        for index in range(7):
            agent_memory.record_interaction(
                chat_id=11, schedule_id=7,
                user_text=f"Вопрос номер {index} про настройку расписания.",
                assistant_text=f"Ответ номер {index} сохранён.",
                intent={"intent": "list_schedule"}, status="ok",
            )
        context = agent_memory.build_context(11, 7, "настройка расписания")
        for index in range(7):
            self.assertIn(f"Вопрос номер {index}", context["chat_summary"])
            self.assertIn(f"Ответ номер {index}", context["chat_summary"])

    def test_explicit_project_architecture_constraint_is_remembered(self) -> None:
        agent_memory.record_interaction(
            chat_id=11, schedule_id=7,
            user_text="Не стоит добавлять ещё агентов; в идеале обойтись без отдельного оптимайзера.",
            assistant_text="Учту это ограничение архитектуры.",
            intent={"intent": "project_preference"}, status="ok",
        )
        context = agent_memory.build_context(22, 7, "архитектура агентов")
        remembered = next(item for item in context["preferences"] if "оптимайзера" in item["value"])
        self.assertEqual(remembered["kind"], "constraint")

    def test_explicit_preferences_are_saved_but_ordinary_commands_are_not(self) -> None:
        agent_memory.record_interaction(
            chat_id=11, schedule_id=7,
            user_text="Создай тренировку в среду в 12:00.",
            assistant_text="Готово.", intent={"intent": "create_event"}, status="ok",
        )
        context = agent_memory.build_context(11, 7, "тренировка")
        self.assertEqual(context["preferences"], [])

        agent_memory.record_interaction(
            chat_id=11, schedule_id=7,
            user_text="Запомни: мне удобнее заниматься после обеда.",
            assistant_text="Сохранил.", intent={"intent": "remember_preference"}, status="ok",
        )
        context = agent_memory.build_context(22, 7, "когда планировать занятия")
        self.assertTrue(context["preferences"])


if __name__ == "__main__":
    unittest.main()
