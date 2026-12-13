FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY step2_search.py ./
COPY data/corpus_2026.jsonl data/fresh_2026.jsonl ./data/

CMD ["python", "step2_search.py"]
