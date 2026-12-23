# Запуск v3

1. Распакуйте архив в отдельную папку. Исходные данные не переносятся автоматически. Для использования личного календаря и чатов сохраните резервную копию ваших данных отдельно.
2. В корне `Secretary-LLM` создайте `.env` из `.env.example` и впишите свой `CLOUD_API_KEY`. Старый ключ не входит в новый архив. Модель выбирается глобально для всех пяти агентов.
3. Установите зависимости:
   ```bash
   python -m pip install -r requirements.txt
   ```
4. Локальная проверка без API (необходимая перед платным запуском):
   ```bash
   python tests_with_key/run_tests.py
   python evaluation/run_offline_benchmark.py
   ```
   Результат offline: `evaluation/offline_v3_validation.json`.
5. Для воспроизведения live-бенчмарка сначала проверьте GigaChat 4 708B:
   ```bash
   python evaluation/run_benchmark.py --model 5 --limit 8 --skip-perplexity --skip-tsr-sequence --skip-unit-tests --case-delay 2
   ```
   Если тест с доступом к модели завершился успешно, полный прогон:
   ```bash
   python evaluation/run_benchmark.py --model 5 --skip-perplexity --skip-tsr-sequence --case-delay 2 --continue-on-provider-error
   ```
   Для остальных моделей можно менять номер 1–4, или запускать отдельно все пять:
   ```bash
   python evaluation/run_benchmark.py --all-models --skip-perplexity --skip-tsr-sequence --budget-rub 100
   ```
   Лимит бюджета мягкий, на каждую модель, оценивается по локальному тарифу и полученному usage между сценариями. Нулевой каталожный тариф preview не гарантирует бесплатный доступ к API. Уточните тарифы и остаток баллов в Cloud.ru; при ошибках часть расхода может быть неизвестна. Если прогон неполный, повторите отдельно нужную модель; не сравнивайте его с полными результатами.
6. Результаты: `evaluation/reports/benchmark_latest.json`, `evaluation/reports/benchmark_latest.md`. Файлы с датой сохраняют историю. Подробные журналы: `logs/benchmark_*.jsonl`. При последовательном запуске разных моделей файлы latest перезаписываются, отправляйте файлы с датой либо результат `--all-models`.
7. Для отчёта: пришлите JSON/MD полного live-прогона v3. Пробные прогоны с `--limit` не подходят для сравнения с полным v2; сравнивайте 210 сценариев. Проверьте раздел `run_coverage` и `llm_exercised_cases`.

**Важно:** CQE — успешные сценарии на рубль, не Perplexity. При неполном usage, неполном прогоне или нулевой каталожной стоимости CQE = N/A.
