from __future__ import annotations

"""Optional log-probability probe. Reports N/A rather than fabricating perplexity."""

import math
import time
from typing import Any


def _logprob_payload(response: Any) -> dict[str, Any] | None:
    metadata = getattr(response, "response_metadata", None) or {}
    extra = getattr(response, "additional_kwargs", None) or {}
    if isinstance(metadata, dict) and isinstance(metadata.get("logprobs"), dict):
        return metadata["logprobs"]
    if isinstance(extra, dict) and isinstance(extra.get("logprobs"), dict):
        return extra["logprobs"]
    return None


def run_perplexity_probe(*, model_id: str, create_llm: Any) -> dict[str, Any]:
    """Compute generated-token PPL only when actual token logprobs are returned.

    This is a diagnostic over each model's generated continuation, not a fully
    comparable cross-model score unless all models are scored on the same forced
    reference continuation by the provider.
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    started = time.perf_counter()
    try:
        llm = create_llm("explanation", model_override=model_id)
        response = llm.bind(logprobs=True, top_logprobs=1).invoke([
            SystemMessage(content="Ответь одной короткой фразой на русском языке."),
            HumanMessage(content="Для проверки выведи ровно фразу: Проверка выполнена."),
        ])
        payload = _logprob_payload(response)
        content = payload.get("content") if isinstance(payload, dict) else None
        values: list[float] = []
        if isinstance(content, list):
            for token in content:
                if isinstance(token, dict) and token.get("logprob") is not None:
                    try:
                        value = float(token["logprob"])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(value):
                        values.append(value)
        usage = getattr(response, "usage_metadata", None) or {}
        metadata = getattr(response, "response_metadata", None) or {}
        if not usage and isinstance(metadata, dict):
            usage = metadata.get("token_usage") or metadata.get("usage") or {}
        input_tokens = usage.get("input_tokens", usage.get("prompt_tokens")) if isinstance(usage, dict) else None
        output_tokens = usage.get("output_tokens", usage.get("completion_tokens")) if isinstance(usage, dict) else None
        if values:
            mean_nll = -sum(values) / len(values)
            ppl = math.exp(mean_nll) if mean_nll < 700 else None
            return {
                "status": "measured" if ppl is not None else "overflow",
                "metric": "generated_output_perplexity",
                "perplexity": round(ppl, 6) if ppl is not None else None,
                "scored_tokens": len(values),
                "mean_negative_log_likelihood": round(mean_nll, 6),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "comparability_note": "Это perplexity сгенерированного продолжения. Выводы между моделями ограничены, поскольку модели могут генерировать разные последовательности; не используйте показатель отдельно от benchmark accuracy и cost.",
            }
        return {
            "status": "unavailable",
            "metric": "generated_output_perplexity",
            "perplexity": None,
            "scored_tokens": 0,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "reason": "API не вернул token-level logprobs; perplexity не вычислялась.",
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "metric": "generated_output_perplexity",
            "perplexity": None,
            "scored_tokens": 0,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "reason": f"{type(exc).__name__}: {str(exc)[:500]}",
        }
