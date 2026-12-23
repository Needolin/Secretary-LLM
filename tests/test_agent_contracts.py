from __future__ import annotations

import unittest

from pydantic import ValidationError

from Application.Agents.common.contracts import AgentTask, make_agent_task


class AgentTaskContractTests(unittest.TestCase):
    def test_work_order_contains_instruction_context_constraints_and_output(self) -> None:
        work_order = make_agent_task(
            instruction="Перекрась выбранные события.",
            user_request="Перекрась учёбу в оранжевый.",
            context={"schedule_id": 4, "event_ids": [2, 5]},
            constraints=["Не меняй дедлайны."],
            expected_output="Число перекрашенных событий.",
        )
        self.assertEqual(work_order["instruction"], "Перекрась выбранные события.")
        self.assertEqual(work_order["context"]["event_ids"], [2, 5])
        self.assertEqual(work_order["constraints"], ["Не меняй дедлайны."])
        self.assertEqual(work_order["expected_output"], "Число перекрашенных событий.")

    def test_work_order_rejects_unscoped_extra_fields(self) -> None:
        with self.assertRaises(ValidationError):
            AgentTask.model_validate({
                "instruction": "Прочитай расписание.",
                "arbitrary_sql": "DELETE FROM events",
            })

    def test_work_order_requires_a_non_empty_instruction(self) -> None:
        with self.assertRaises(ValidationError):
            make_agent_task(instruction="   ")


if __name__ == "__main__":
    unittest.main()
