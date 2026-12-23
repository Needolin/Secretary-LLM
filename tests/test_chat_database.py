from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Application.Database import chat_database


class ChatDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.chat_file_patch = patch.object(
            chat_database, "CHATS_FILE", Path(self.temp_dir.name) / "chats.json"
        )
        self.chat_file_patch.start()
        self.schedule_patch = patch.object(
            chat_database.database,
            "get_schedule",
            return_value={"id": 7, "name": "Учёба", "period": "Week"},
        )
        self.schedule_patch.start()

    def tearDown(self) -> None:
        self.schedule_patch.stop()
        self.chat_file_patch.stop()
        self.temp_dir.cleanup()

    def test_create_chat_and_auto_title_from_first_message(self) -> None:
        chat = chat_database.create_chat(7)
        self.assertEqual(chat["title"], "Новый чат")
        self.assertEqual(chat["schedule_id"], 7)

        chat_database.add_chat_message(chat["id"], "user", "Подготовь мне день")
        updated = chat_database.get_chat(chat["id"])
        self.assertEqual(updated["title"], "Подготовь мне день")
        self.assertEqual(len(updated["messages"]), 1)

    def test_pin_orders_chat_before_unpinned(self) -> None:
        first = chat_database.create_chat(7, "Первый")
        second = chat_database.create_chat(7, "Второй")
        chat_database.toggle_chat_pin(first["id"])

        chats = chat_database.load_chats(7)
        self.assertEqual(chats[0]["id"], first["id"])
        self.assertTrue(chats[0]["pinned"])
        self.assertFalse(chats[1]["pinned"])

        chat_database.toggle_chat_pin(first["id"])
        self.assertFalse(chat_database.get_chat(first["id"])["pinned"])

    def test_delete_chat_removes_messages(self) -> None:
        chat = chat_database.create_chat(7)
        chat_database.add_chat_message(chat["id"], "user", "Привет")
        chat_database.delete_chat(chat["id"])
        self.assertEqual(chat_database.load_chats(), [])

    def test_reject_empty_message(self) -> None:
        chat = chat_database.create_chat(7)
        with self.assertRaises(ValueError):
            chat_database.add_chat_message(chat["id"], "user", "   ")

    def test_chat_undo_snapshot_is_saved_and_cleared(self) -> None:
        chat = chat_database.create_chat(7)
        snapshot = {"schedule_id": 7, "before_events": [], "after_events": [{"id": 1}]}
        chat_database.set_chat_undo(chat["id"], snapshot)
        self.assertEqual(chat_database.get_chat(chat["id"])["undo"], snapshot)
        chat_database.clear_chat_undo(chat["id"])
        self.assertNotIn("undo", chat_database.get_chat(chat["id"]))

    def test_retry_is_allowed_only_for_latest_failed_user_turn(self) -> None:
        command = "Покажи расписание"
        retryable_messages = [
            {"role": "user", "content": command},
            {"role": "assistant", "content": "Сбой подключения", "metadata": {"retryable": True}},
        ]
        self.assertTrue(chat_database.is_retryable_turn(retryable_messages, command))
        self.assertFalse(chat_database.is_retryable_turn(retryable_messages, "Другой запрос"))
        self.assertFalse(chat_database.is_retryable_turn([
            retryable_messages[1], retryable_messages[0],
        ], command))
        self.assertFalse(chat_database.is_retryable_turn([
            *retryable_messages, {"role": "user", "content": "Новый запрос"},
        ], command))
        self.assertFalse(chat_database.is_retryable_turn([
            {"role": "user", "content": command},
            {"role": "assistant", "content": "Ошибка", "metadata": {"retryable": False}},
        ], command))

    def test_retryable_flag_is_preserved_in_message_metadata(self) -> None:
        chat = chat_database.create_chat(7)
        chat_database.add_chat_message(
            chat["id"], "assistant", "Сбой подключения", metadata={"retryable": True, "secret": "drop"}
        )
        metadata = chat_database.get_chat(chat["id"])["messages"][0]["metadata"]
        self.assertEqual(metadata, {"retryable": True})

    def test_schedule_has_only_one_current_undo_across_its_chats(self) -> None:
        first = chat_database.create_chat(7, "Первый")
        second = chat_database.create_chat(7, "Второй")
        chat_database.set_chat_undo(first["id"], {"schedule_id": 7})
        chat_database.set_chat_undo(second["id"], {"schedule_id": 7})
        chat_database.clear_schedule_undos(7)
        self.assertNotIn("undo", chat_database.get_chat(first["id"]))
        self.assertNotIn("undo", chat_database.get_chat(second["id"]))


if __name__ == "__main__":
    unittest.main()
