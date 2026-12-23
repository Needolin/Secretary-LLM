from __future__ import annotations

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

from Application.Agents.common.observability import trace_scope
from Application.Database import model_settings
from Application.Agents.common.runtime import (
    AGENT_PROFILES,
    AgentRuntimeError,
    create_agent_llm,
    load_agent_settings,
    run_tool_once,
)


class ToolArgs(BaseModel):
    value: int


class FakeTool:
    name = "approved_tool"

    def invoke(self, arguments):
        return arguments


class FakeLLM:
    def __init__(self, calls):
        self.calls = calls
        self.expected_tool = None

    def bind_tools(self, tools, tool_choice):
        self.expected_tool = (tools[0].name, tool_choice)
        return self

    def invoke(self, messages):
        return SimpleNamespace(tool_calls=self.calls)


class AgentRuntimeTests(unittest.TestCase):
    def setUp(self):
        self._settings_temp = tempfile.TemporaryDirectory()
        self._settings_patch = patch.object(
            model_settings, "MODEL_SETTINGS_FILE", Path(self._settings_temp.name) / "model_settings.json"
        )
        self._settings_patch.start()

    def tearDown(self):
        self._settings_patch.stop()
        self._settings_temp.cleanup()

    def test_every_agent_has_an_independent_profile(self):
        self.assertEqual(
            set(AGENT_PROFILES),
            {"orchestrator", "task", "planner", "conflict", "explanation"},
        )
        self.assertEqual(len({profile["temperature"] for profile in AGENT_PROFILES.values()}), 2)

    def test_agent_settings_read_individual_overrides(self):
        env = {
            "CLOUD_API_KEY": "test-key",
            "CLOUD_MODEL": "openai/gpt-oss-120b",
            "PLANNER_TEMPERATURE": "0.2",
            "PLANNER_TOP_P": "0.4",
            "PLANNER_TOP_K": "25",
            "PLANNER_MAX_TOKENS": "700",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = load_agent_settings("planner")
        self.assertEqual(settings.model, "openai/gpt-oss-120b")
        self.assertEqual(settings.temperature, 0.2)
        self.assertEqual(settings.top_p, 0.4)
        self.assertEqual(settings.top_k, 25)
        self.assertEqual(settings.max_tokens, 700)
        self.assertEqual(settings.sampling_mode, "top_p")

    def test_top_k_mode_is_opt_in_and_mutually_exclusive(self):
        with patch.dict(os.environ, {"CLOUD_API_KEY": "test-key", "CLOUD_SAMPLING_MODE": "top_k"}, clear=True):
            settings = load_agent_settings("task")
        self.assertEqual(settings.sampling_mode, "top_k")

    def test_rejects_out_of_range_sampling_settings(self):
        with patch.dict(os.environ, {"CLOUD_API_KEY": "test-key", "TASK_TOP_P": "1.5"}, clear=True):
            with self.assertRaises(RuntimeError):
                load_agent_settings("task")

    def test_llm_factory_sends_only_the_selected_sampling_parameter(self):
        module = types.ModuleType("langchain_openai")
        captured = {}

        class FakeChatOpenAI:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        module.ChatOpenAI = FakeChatOpenAI
        with patch.dict(sys.modules, {"langchain_openai": module}):
            with patch.dict(os.environ, {
                "CLOUD_API_KEY": "test-key",
                "CLOUD_MODEL": "openai/gpt-oss-120b",
                "CLOUD_SAMPLING_MODE": "top_p",
            }, clear=True):
                create_agent_llm("orchestrator")
                self.assertIn("top_p", captured)
                self.assertNotIn("extra_body", captured)
            captured.clear()
            with patch.dict(os.environ, {
                "CLOUD_API_KEY": "test-key",
                "CLOUD_MODEL": "openai/gpt-oss-120b",
                "CLOUD_SAMPLING_MODE": "top_k",
            }, clear=True):
                create_agent_llm("orchestrator")
                self.assertNotIn("top_p", captured)
                self.assertEqual(captured["extra_body"], {"top_k": AGENT_PROFILES["orchestrator"]["top_k"]})

    def test_llm_factory_logs_selected_model_without_logging_credentials(self):
        module = types.ModuleType("langchain_openai")
        module.ChatOpenAI = lambda **kwargs: SimpleNamespace(options=kwargs)
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_file = Path(temp_dir) / "trace.jsonl"
            with patch.dict(sys.modules, {"langchain_openai": module}):
                with patch.dict(os.environ, {
                    "CLOUD_API_KEY": "secret-test-cloud-key",
                    "CLOUD_MODEL": "openai/gpt-oss-120b",
                    "SECRETARY_AGENT_TRACE": "1",
                    "SECRETARY_TRACE_FILE": str(trace_file),
                }, clear=True):
                    with trace_scope(command="model setup"):
                        create_agent_llm("planner")
            raw = trace_file.read_text(encoding="utf-8")
            self.assertNotIn("secret-test-cloud-key", raw)
            records = [json.loads(line) for line in raw.splitlines()]
            model_record = next(record for record in records if record["event"] == "agent.model_configured")
            self.assertEqual(model_record["agent"], "planner")
            self.assertEqual(model_record["model"], "openai/gpt-oss-120b")
            self.assertEqual(model_record["sampling_mode"], "top_p")

    def test_tool_harness_executes_one_validated_call(self):
        messages_package = types.ModuleType("langchain_core")
        messages_package.__path__ = []
        messages_module = types.ModuleType("langchain_core.messages")
        messages_module.HumanMessage = lambda content: ("human", content)
        messages_module.SystemMessage = lambda content: ("system", content)
        calls = [{"name": "approved_tool", "args": {"value": 7}}]
        llm = FakeLLM(calls)
        with patch.dict(sys.modules, {
            "langchain_core": messages_package,
            "langchain_core.messages": messages_module,
        }):
            result = run_tool_once(
                llm=llm,
                tool=FakeTool(),
                system_prompt="system",
                user_content="request",
                args_schema=ToolArgs,
            )
        self.assertEqual(result, {"value": 7})
        self.assertEqual(llm.expected_tool, ("approved_tool", "approved_tool"))

    def test_tool_harness_rejects_wrong_tool(self):
        messages_package = types.ModuleType("langchain_core")
        messages_package.__path__ = []
        messages_module = types.ModuleType("langchain_core.messages")
        messages_module.HumanMessage = lambda content: content
        messages_module.SystemMessage = lambda content: content
        with patch.dict(sys.modules, {
            "langchain_core": messages_package,
            "langchain_core.messages": messages_module,
        }):
            with self.assertRaises(AgentRuntimeError):
                run_tool_once(
                    llm=FakeLLM([{"name": "unapproved_tool", "args": {"value": 7}}]),
                    tool=FakeTool(),
                    system_prompt="system",
                    user_content="request",
                    args_schema=ToolArgs,
                )

    def test_tool_harness_requires_exactly_one_call(self):
        messages_package = types.ModuleType("langchain_core")
        messages_package.__path__ = []
        messages_module = types.ModuleType("langchain_core.messages")
        messages_module.HumanMessage = lambda content: content
        messages_module.SystemMessage = lambda content: content
        with patch.dict(sys.modules, {
            "langchain_core": messages_package,
            "langchain_core.messages": messages_module,
        }):
            with self.assertRaises(AgentRuntimeError):
                run_tool_once(
                    llm=FakeLLM([]),
                    tool=FakeTool(),
                    system_prompt="system",
                    user_content="request",
                    args_schema=ToolArgs,
                )


if __name__ == "__main__":
    unittest.main()
