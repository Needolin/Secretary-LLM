from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any


DATABASE_DIR = Path(__file__).resolve().parent
MODEL_SETTINGS_FILE = DATABASE_DIR / "model_settings.json"
_LOCK = threading.RLock()

# Порядок в интерфейсе: от базовой модели к предполагаемому высокому уровню; не измеренный рейтинг.
MODEL_OPTIONS: list[dict[str, Any]] = [{'id': 'ai-sage/GigaChat3-10B-A1.8B',
  'name': 'GigaChat 3 · 10B',
  'provider': 'GigaChat',
  'glyph': 'G',
  'input_price': '12,20 ₽',
  'output_price': '12,20 ₽',
  'input_price_value': 12.2,
  'output_price_value': 12.2,
  'quality': '#E45B5B',
  'tier': 'Базовая',
  'hint': 'Минимальная стоимость среди платных'},
 {'id': 'openai/gpt-oss-120b',
  'name': 'GPT-OSS · 120B',
  'provider': 'OpenAI',
  'glyph': 'O',
  'input_price': '15,86 ₽',
  'output_price': '61,00 ₽',
  'input_price_value': 15.86,
  'output_price_value': 61,
  'quality': '#E99A4E',
  'tier': 'Reasoning',
  'hint': 'Внутренняя open-weight модель'},
 {'id': 'GigaChat/GigaChat-4-37B-A3',
  'name': 'GigaChat 4 · 37B',
  'provider': 'GigaChat',
  'glyph': 'G4',
  'input_price': '45,01 ₽',
  'output_price': '185,06 ₽',
  'input_price_value': 45.01,
  'output_price_value': 185.06,
  'quality': '#D3C65A',
  'tier': 'Сбалансированная',
  'hint': 'Reasoning и Function Calling'},
 {'id': 'ai-sage/GigaChat3.5-432B-A28B',
  'name': 'GigaChat 3.5 · 432B',
  'provider': 'GigaChat',
  'glyph': 'G3',
  'input_price': '96,22 ₽',
  'output_price': '288,60 ₽',
  'input_price_value': 96.22,
  'output_price_value': 288.6,
  'quality': '#83B96F',
  'tier': 'Продвинутая',
  'hint': 'Модель с большим числом параметров'},
 {'id': 'GigaChat/GigaChat-4-708B-A41',
  'name': 'GigaChat 4 · 708B',
  'provider': 'GigaChat',
  'glyph': '4P',
  'input_price': 'Бесплатно',
  'output_price': 'Бесплатно',
  'input_price_value': 0,
  'output_price_value': 0,
  'quality': '#35B982',
  'tier': 'Preview · крупная',
  'hint': 'Бесплатный Preview по каталогу; доступ и тарификация могут измениться'}]

MODEL_BY_ID = {item["id"]: item for item in MODEL_OPTIONS}
DEFAULT_MODEL_ID = "GigaChat/GigaChat-4-37B-A3"
LEGACY_MODEL_IDS = {'openai/gpt-5-nano': 'openai/gpt-oss-120b',
 'openai/gpt-5-mini': 'openai/gpt-oss-120b',
 'Qwen/Qwen3.6-35B-A3B': 'GigaChat/GigaChat-4-37B-A3',
 'Qwen/Qwen3-Coder-Next': 'GigaChat/GigaChat-4-37B-A3',
 'deepseek/deepseek-v3.2': 'ai-sage/GigaChat3.5-432B-A28B',
 'deepseek-ai/DeepSeek-V4-Pro': 'ai-sage/GigaChat3.5-432B-A28B',
 'openai/gpt-5.5-pro': 'GigaChat/GigaChat-4-708B-A41'}

def canonicalize_model_id(model_id: str | None) -> str:
    raw = str(model_id or "").strip()
    if not raw:
        return DEFAULT_MODEL_ID
    if raw in MODEL_BY_ID:
        return raw
    return LEGACY_MODEL_IDS.get(raw, raw)


def get_selected_model() -> str | None:
    with _LOCK:
        if not MODEL_SETTINGS_FILE.exists():
            return None
        try:
            data = json.loads(MODEL_SETTINGS_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        selected = data.get("model") if isinstance(data, dict) else None
        if not isinstance(selected, str) or not selected.strip():
            return None
        canonical = canonicalize_model_id(selected)
        if canonical not in MODEL_BY_ID:
            return None
        if canonical != selected:
            DATABASE_DIR.mkdir(parents=True, exist_ok=True)
            temporary = MODEL_SETTINGS_FILE.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps({"model": canonical}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary.replace(MODEL_SETTINGS_FILE)
        return canonical


def set_selected_model(model_id: str) -> dict[str, Any]:
    if model_id not in MODEL_BY_ID:
        raise ValueError("Эта модель не входит в список поддерживаемых моделей.")
    option = MODEL_BY_ID[model_id]
    with _LOCK:
        DATABASE_DIR.mkdir(parents=True, exist_ok=True)
        temporary = MODEL_SETTINGS_FILE.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps({"model": model_id}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(MODEL_SETTINGS_FILE)
    return dict(option)


def clear_selected_model() -> None:
    with _LOCK:
        try:
            MODEL_SETTINGS_FILE.unlink(missing_ok=True)
        except OSError:
            pass


def get_model_option(model_id: str | None) -> dict[str, Any]:
    canonical = canonicalize_model_id(model_id)
    return dict(MODEL_BY_ID.get(canonical, MODEL_BY_ID[DEFAULT_MODEL_ID]))
