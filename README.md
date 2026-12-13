# HW2: индекс Milvus и качество поиска

Этот архив содержит самостоятельный шаг 2 для корпуса из страниц Википедии о событиях 2026 года. Вопросы с ответами и подтверждающими цитатами лежат в `data/fresh_2026.jsonl`.

## Состав

- `step2_search.py` — две нарезки, кэш эмбеддингов VseLLM, коллекции Milvus, фильтр, recall@k и BM25 + RRF.
- `data/corpus_2026.jsonl` — корпус.
- `data/fresh_2026.jsonl` — вопросы и эталонные цитаты.
- `docker-compose.yml`, `Dockerfile`, `.dockerignore` — Milvus и скрипт в двух контейнерах.
- `requirements.txt`, `.env.example`, `.gitignore` — зависимости и настройка.

## Как запустить

Команды ниже приведены для получателя архива. При подготовке handoff они **не выполнялись**.

Скопировать `.env.example` в `.env` и заполнить `VSELLM_API_KEY`. Затем:

```bash
docker compose up --build
```

Compose поднимет два основных сервиса: `milvus` и `step2`. Скрипт дождётся healthcheck Milvus, выполнится один раз и завершится; Milvus продолжит работать. Для повторного запуска после изменения данных или кода: `docker compose run --build --rm step2`. Веб-интерфейс Attu опционален: `docker compose --profile ui up -d attu`.

Для запуска без Docker понадобятся Python и отдельный Milvus. Установить зависимости можно через `python -m pip install -r requirements.txt`, затем запустить `python step2_search.py`. Для Milvus Lite вместо отдельного сервера можно указать локальный URI (если пакет и версия клиента поддерживают этот режим):

```bash
python step2_search.py --milvus-uri ./step2_results/milvus_lite.db
```

Результаты появятся в `step2_results/`: `STEP2_REPORT.md`, `recall_at_k.png`, `metrics.json`, `filter_example.json` и `embedding_cache.sqlite3`. Повторный запуск использует кэш для той же модели, размерности и текста. Если коллекция уже существует и число строк совпадает, скрипт повторно её не заполняет.


