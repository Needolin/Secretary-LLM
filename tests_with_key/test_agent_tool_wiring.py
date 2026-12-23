from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import BaseModel

from Application.Agents.common.observability import trace_event, trace_scope
from Application.Agents.common.runtime import run_tool_once

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGENT_FILES = [
    PROJECT_ROOT / "Application/Agents/TaskAgent/Agent.py",
    PROJECT_ROOT / "Application/Agents/PlannerAgent/Agent.py",
    PROJECT_ROOT / "Application/Agents/ConflictAgent/Agent.py",
    PROJECT_ROOT / "Application/Agents/ExplanationAgent/Agent.py",
]


class AgentToolWiringTests(unittest.TestCase):
    def test_structured_tool_constructors_have_only_supported_arguments(self):
        """Agent labels belong to run_tool_once, not StructuredTool.from_function."""
        invalid: list[str] = []
        for path in AGENT_FILES:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                is_structured_tool = (
                    isinstance(func, ast.Attribute)
                    and func.attr == "from_function"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "StructuredTool"
                )
                if is_structured_tool and any(keyword.arg == "agent_name" for keyword in node.keywords):
                    invalid.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}")
        self.assertEqual(invalid, [], "Unsupported agent_name passed to StructuredTool: " + ", ".join(invalid))

    def test_tool_harness_trace_contains_work_order_and_function_call(self):
        class Args(BaseModel):
            value: int

        class Tool:
            name = "approved_tool"

            def invoke(self, arguments):
                return {"success": True, **arguments}

        class FakeLLM:
            def bind_tools(self, tools, tool_choice):
                self.tool_name = tools[0].name
                self.tool_choice = tool_choice
                return self

            def invoke(self, messages):
                return SimpleNamespace(tool_calls=[{"name": "approved_tool", "args": {"value": 17}}])

        messages_package = types.ModuleType("langchain_core")
        messages_package.__path__ = []
        messages_module = types.ModuleType("langchain_core.messages")
        messages_module.HumanMessage = lambda content: ("human", content)
        messages_module.SystemMessage = lambda content: ("system", content)

        with tempfile.TemporaryDirectory() as temp_dir:
            trace_file = Path(temp_dir) / "trace.jsonl"
            with patch.dict(sys.modules, {
                "langchain_core": messages_package,
                "langchain_core.messages": messages_module,
            }):
                with patch.dict(os.environ, {
                    "SECRETARY_AGENT_TRACE": "1",
                    "SECRETARY_TRACE_FILE": str(trace_file),
                    "SECRETARY_TRACE_PROMPTS": "1",
                }, clear=False):
                    with trace_scope(command="проверь работу агента"):
                        result = run_tool_once(
                            llm=FakeLLM(),
                            tool=Tool(),
                            system_prompt="system prompt",
                            user_content=json.dumps({
                                "instruction": "Выполни утверждённую операцию",
                                "context": {"event_id": 8, "api_key": "never-log-this"},
                            }, ensure_ascii=False),
                            args_schema=Args,
                            agent_name="TaskAgent",
                        )
            self.assertEqual(result, {"success": True, "value": 17})
            records = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]

        by_event = {record["event"]: record for record in records}
        self.assertIn("agent.work_order", by_event)
        self.assertIn("agent.tool_call.received", by_event)
        self.assertIn("agent.tool_call.validated", by_event)
        self.assertIn("agent.tool_call.completed", by_event)
        work_order = by_event["agent.work_order"]["work_order"]
        self.assertEqual(work_order["context"]["event_id"], 8)
        self.assertEqual(work_order["context"]["api_key"], "[REDACTED]")
        self.assertEqual(by_event["agent.tool_call.validated"]["arguments"]["value"], 17)

    def test_trace_redacts_secrets_and_keeps_operational_details(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_file = Path(temp_dir) / "trace.jsonl"
            with patch.dict(os.environ, {
                "SECRETARY_AGENT_TRACE": "1",
                "SECRETARY_TRACE_FILE": str(trace_file),
            }, clear=False):
                with trace_scope(command="test command", chat_id=3, schedule_id=4):
                    trace_event(
                        "test.operational_event",
                        agent="TaskAgent",
                        action="update_event",
                        arguments={"event_id": 9, "api_key": "do-not-log", "title": "Репетиторство"},
                    )
            records = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
            event = next(record for record in records if record["event"] == "test.operational_event")
            self.assertEqual(event["agent"], "TaskAgent")
            self.assertEqual(event["arguments"]["event_id"], 9)
            self.assertEqual(event["arguments"]["title"], "Репетиторство")
            self.assertEqual(event["arguments"]["api_key"], "[REDACTED]")
            self.assertNotIn("do-not-log", trace_file.read_text(encoding="utf-8"))

    def test_trace_redacts_raw_cloud_api_key_even_inside_error_text(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_file = Path(temp_dir) / "trace.jsonl"
            with patch.dict(os.environ, {
                "SECRETARY_AGENT_TRACE": "1",
                "SECRETARY_TRACE_FILE": str(trace_file),
                "CLOUD_API_KEY": "secret-cloud-key-for-test-123",
            }, clear=False):
                with trace_scope(command="test command"):
                    trace_event("agent.operation.failed", error="request failed with secret-cloud-key-for-test-123")
            content = trace_file.read_text(encoding="utf-8")
            self.assertNotIn("secret-cloud-key-for-test-123", content)
            self.assertIn("[REDACTED_SECRET]", content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
