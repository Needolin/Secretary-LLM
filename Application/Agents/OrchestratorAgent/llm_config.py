from __future__ import annotations

from Application.Agents.common.runtime import BASE_URL, DEFAULT_MODEL, PROJECT_ROOT, create_agent_llm, load_agent_settings


def load_cloud_settings() -> tuple[str, str, str]:
    settings = load_agent_settings("orchestrator")
    return settings.api_key, BASE_URL, settings.model


def create_chat_model(agent_name: str = "orchestrator"):
    return create_agent_llm(agent_name)
