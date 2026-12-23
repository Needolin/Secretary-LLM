from __future__ import annotations

import os
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Type

from dotenv import load_dotenv
from pydantic import BaseModel

from Application.Agents.common.observability import trace_event, text_fingerprint


PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASE_URL = "https://foundation-models.api.cloud.ru/v1"
from Application.Database.model_settings import DEFAULT_MODEL_ID
DEFAULT_MODEL = DEFAULT_MODEL_ID

AGENT_PROFILES = {
    "orchestrator": {"temperature": 0.0, "top_p": 0.25, "top_k": 40, "max_tokens": 4096},
    "task": {"temperature": 0.0, "top_p": 0.25, "top_k": 20, "max_tokens": 3072},
    "planner": {"temperature": 0.1, "top_p": 0.35, "top_k": 30, "max_tokens": 4096},
    "conflict": {"temperature": 0.0, "top_p": 0.25, "top_k": 20, "max_tokens": 4096},
    "explanation": {"temperature": 0.1, "top_p": 0.35, "top_k": 40, "max_tokens": 2048},
}


@dataclass(frozen=True)
class AgentSettings:
    agent: str
    api_key: str
    model: str
    temperature: float
    top_p: float
    top_k: int
    max_tokens: int
    sampling_mode: str


class AgentRuntimeError(RuntimeError):
    pass


def load_agent_settings(agent_name: str, model_override: str | None = None) -> AgentSettings:
    agent = agent_name.strip().lower()
    if agent not in AGENT_PROFILES:
        raise ValueError(f"Неизвестный агент: {agent_name}")

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    prefix = agent.upper()
    profile = AGENT_PROFILES[agent]
    api_key = os.getenv("CLOUD_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Не найден CLOUD_API_KEY. Создайте .env по образцу .env.example."
        )

    from Application.Database.model_settings import MODEL_BY_ID, canonicalize_model_id, get_selected_model

    selected_model = get_selected_model()
    default_model = canonicalize_model_id(os.getenv("CLOUD_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL)
    # Explicit experiment override is highest priority and applies uniformly to all agents.
    experiment_model = str(model_override or os.getenv("SECRETARY_EVAL_MODEL", "")).strip()
    if experiment_model:
        canonical_experiment_model = canonicalize_model_id(experiment_model)
        if canonical_experiment_model not in MODEL_BY_ID:
            raise RuntimeError(f"Модель {experiment_model!r} не входит в список поддерживаемых моделей.")
        selected_model = canonical_experiment_model
    # One global model for every agent; old per-agent variables are intentionally ignored.
    model = selected_model or default_model
    if model not in MODEL_BY_ID:
        raise RuntimeError(f"Модель {model!r} не входит в бюджетный список моделей.")
    temperature = _float_setting(f"{prefix}_TEMPERATURE", profile["temperature"], 0.0, 2.0)
    top_p = _float_setting(f"{prefix}_TOP_P", profile["top_p"], 0.0, 1.0)
    top_k = _int_setting(f"{prefix}_TOP_K", profile["top_k"], 1, 200)
    max_tokens = _int_setting(f"{prefix}_MAX_TOKENS", profile["max_tokens"], 64, 8192)
    sampling_mode = os.getenv("CLOUD_SAMPLING_MODE", "top_p").strip().lower()
    if sampling_mode not in {"top_p", "top_k"}:
        raise RuntimeError("CLOUD_SAMPLING_MODE должен быть top_p или top_k.")

    return AgentSettings(
        agent=agent,
        api_key=api_key,
        model=model,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_tokens,
        sampling_mode=sampling_mode,
    )


def create_agent_llm(agent_name: str, model_override: str | None = None):
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Не установлены зависимости LangChain. Выполните: python -m pip install -r requirements.txt"
        ) from exc

    settings = load_agent_settings(agent_name, model_override=model_override)
    retries = 0  # retries are handled explicitly for inference only
    timeout = 90 if "708b" in settings.model.casefold() else 60
    trace_event(
        "agent.model_configured",
        agent=settings.agent,
        model=settings.model,
        temperature=settings.temperature,
        top_p=settings.top_p if settings.sampling_mode == "top_p" else None,
        top_k=settings.top_k if settings.sampling_mode == "top_k" else None,
        sampling_mode=settings.sampling_mode,
        max_tokens=settings.max_tokens,
        timeout_seconds=timeout,
        max_retries=retries,
    )
    options: dict[str, Any] = {
        "api_key": settings.api_key,
        "base_url": BASE_URL,
        "model": settings.model,
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "timeout": timeout,
        "max_retries": retries,
        "use_responses_api": False,
    }
    if settings.sampling_mode == "top_p":
        options["top_p"] = settings.top_p
    else:
        options["extra_body"] = {"top_k": settings.top_k}
    # Qwen supports this vLLM option; Cloud.ru gateway support may vary.
    # Send it only if explicitly configured and only for the matching model family.
    thinking = os.getenv("CLOUD_QWEN_THINKING", "default").strip().lower()
    if thinking not in {"default", "on", "off"}:
        raise RuntimeError("CLOUD_QWEN_THINKING должен быть default, on или off.")
    if thinking != "default" and settings.model.lower().startswith(("qwen/qwen3.5", "qwen/qwen3.6")):
        options.setdefault("extra_body", {})["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}
    return ChatOpenAI(**options)


def provider_error_info(exc: Exception) -> dict[str, Any]:
    """Classify transport errors without storing request contents or API keys."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    name = type(exc).__name__
    low = name.casefold()
    transient = status in {408, 429, 500, 502, 503, 504} or (
        status is None and any(x in low for x in ("timeout", "connection", "ratelimit", "internalserver")))
    return {"error_type": name, "http_status": status, "retryable": transient}


def invoke_with_transport_retry(runnable: Any, messages: list, agent_name: str):
    """Retry inference only, before a tool or a calendar write is executed."""
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            return runnable.invoke(messages)
        except Exception as exc:
            info = provider_error_info(exc)
            again = info["retryable"] and attempt < max_attempts
            trace_event("agent.provider_error", agent=agent_name, attempt=attempt,
                        will_retry=again, **info)
            if not again:
                raise
            delay = 2 ** attempt
            try:
                retry_after = getattr(getattr(exc, "response", None), "headers", {}).get("Retry-After")
                if retry_after is not None:
                    delay = max(delay, float(retry_after))
            except (TypeError, ValueError):
                pass
            time.sleep(min(delay, 30))
    raise RuntimeError("Unreachable retry state")


def run_tool_once(
    *,
    llm: Any,
    tool: Any,
    system_prompt: str,
    user_content: str,
    args_schema: Type[BaseModel],
    agent_name: str | None = None,
) -> Any:
    """Выполняет один разрешённый вызов инструмента с проверкой схемы."""
    agent_label = agent_name or tool.name
    started_at = time.perf_counter()
    trace_event(
        "agent.tool_call.started", agent=agent_label, tool=tool.name,
        prompt_fingerprint=text_fingerprint(user_content),
        prompt_characters=len(user_content),
    )
    include_context = os.getenv("SECRETARY_TRACE_PROMPTS", "1").strip().casefold() not in {"0", "false", "no", "off"}
    if include_context:
        try:
            work_order = json.loads(user_content)
        except (json.JSONDecodeError, TypeError):
            work_order = {"text": str(user_content)[:8000]}
        trace_event(
            "agent.work_order", agent=agent_label, tool=tool.name,
            work_order=work_order,
        )
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
    except ImportError as exc:
        raise AgentRuntimeError("Не установлен langchain-core.") from exc

    try:
        choice = os.getenv("CLOUD_TOOL_CHOICE", "named").strip().lower()
        if choice not in {"named", "auto", "required"}:
            raise AgentRuntimeError("CLOUD_TOOL_CHOICE должен быть named, auto или required.")
        response = invoke_with_transport_retry(llm.bind_tools([tool], tool_choice=tool.name if choice == "named" else choice), [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_content),
        ], agent_label)
    except Exception as exc:
        trace_event(
            "agent.tool_call.model_error", agent=agent_label, tool=tool.name,
            error_type=type(exc).__name__, error=str(exc),
        )
        raise AgentRuntimeError(f"Не удалось получить вызов инструмента: {exc}") from exc

    calls = getattr(response, "tool_calls", None) or []
    invalid_calls = getattr(response, "invalid_tool_calls", None) or []
    metadata = getattr(response, "response_metadata", None) or {}
    usage = _extract_token_usage(response)
    trace_event("agent.model_response", agent=agent_label, tool=tool.name,
                finish_reason=metadata.get("finish_reason"),
                valid_call_count=len(calls), invalid_call_count=len(invalid_calls),
                input_count=usage.get("input_tokens"), output_count=usage.get("output_tokens"),
                total_count=usage.get("total_tokens"), usage_available=usage.get("available"),
                model=getattr(llm, "model_name", None) or getattr(llm, "model", None),
                duration_ms=round((time.perf_counter() - started_at) * 1000, 2))
    if len(calls) != 1 or invalid_calls:
        trace_event(
            "agent.tool_call.rejected", agent=agent_label, tool=tool.name,
            reason="invalid_tool_call_count", received_count=len(calls),
        )
        raise AgentRuntimeError("Модель должна вернуть ровно один вызов инструмента.")

    call = calls[0]
    trace_event(
        "agent.tool_call.received", agent=agent_label, tool=tool.name,
        received_tool=call.get("name"), raw_arguments=call.get("args") or {},
    )
    if call.get("name") != tool.name:
        trace_event(
            "agent.tool_call.rejected", agent=agent_label, tool=tool.name,
            reason="wrong_tool", received_tool=call.get("name"),
        )
        raise AgentRuntimeError("Модель выбрала недопустимый инструмент.")

    try:
        arguments = args_schema.model_validate(call.get("args") or {})
        validated_arguments = arguments.model_dump(exclude_none=True)
        trace_event(
            "agent.tool_call.validated", agent=agent_label, tool=tool.name,
            arguments=validated_arguments,
        )
        result = tool.invoke(validated_arguments)
        trace_event(
            "agent.tool_call.completed", agent=agent_label, tool=tool.name,
            result_summary=_result_summary(result),
            duration_ms=round((time.perf_counter() - started_at) * 1000, 2),
        )
        return result
    except Exception as exc:
        trace_event(
            "agent.tool_call.execution_error", agent=agent_label, tool=tool.name,
            error_type=type(exc).__name__, error=str(exc),
        )
        raise AgentRuntimeError(f"Аргументы инструмента не прошли проверку: {exc}") from exc



def _extract_token_usage(response: Any) -> dict[str, Any]:
    """Normalize LangChain/OpenAI-compatible token usage without guessing."""
    usage = getattr(response, "usage_metadata", None) or {}
    metadata = getattr(response, "response_metadata", None) or {}
    if not usage and isinstance(metadata, dict):
        usage = metadata.get("token_usage") or metadata.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
    output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
    total_tokens = usage.get("total_tokens")
    try:
        input_tokens = int(input_tokens) if input_tokens is not None else None
        output_tokens = int(output_tokens) if output_tokens is not None else None
        total_tokens = int(total_tokens) if total_tokens is not None else None
    except (TypeError, ValueError):
        input_tokens = output_tokens = total_tokens = None
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "available": input_tokens is not None or output_tokens is not None,
    }


def _result_summary(value: Any) -> Any:
    if isinstance(value, dict):
        summary = {key: value.get(key) for key in (
            "success", "status", "action", "message", "event_id", "task_id",
            "created_count", "updated_count", "deleted_count", "moved_count",
        ) if key in value}
        for collection in ("events", "tasks", "items"):
            if isinstance(value.get(collection), list):
                summary[f"{collection}_count"] = len(value[collection])
        return summary or {"result_type": "dict", "keys": sorted(value.keys())[:40]}
    return {"result_type": type(value).__name__}


def _float_setting(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name)
    try:
        value = default if raw is None or raw.strip() == "" else float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} должен быть числом.") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"{name} должен находиться в диапазоне {minimum}–{maximum}.")
    return value


def _int_setting(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    try:
        value = default if raw is None or raw.strip() == "" else int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} должен быть целым числом.") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"{name} должен находиться в диапазоне {minimum}–{maximum}.")
    return value
