"""Homework 2, step 2: chunking, VseLLM embeddings, Milvus and retrieval QA.

Run only when ready to make API calls and use a running Milvus instance.
The script never downloads the corpus and never calls a chat model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from dotenv import load_dotenv
from pymilvus import MilvusClient


ROOT = Path(__file__).resolve().parent
TOKEN_RE = re.compile(r"\w+", re.UNICODE)
NUMBERS = {word: str(n) for n, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split()
)}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def line_chunks(page: dict) -> list[dict]:
    """Keep each event line whole; attach the current section heading."""
    result: list[dict] = []
    section = ""
    for raw in page["text"].splitlines():
        line = " ".join(raw.split())
        if re.fullmatch(r"=+\s*[^=]+?\s*=+", line):
            section = line.strip("= ")
        elif len(line) > 40:
            result.append({"page": page["page"], "section": section,
                           "url": page["url"], "text": line})
    return result


def char_chunks(page: dict, size: int = 400) -> list[dict]:
    text = " ".join(page["text"].split())
    return [{"page": page["page"], "section": "", "url": page["url"],
             "text": text[i:i + size]} for i in range(0, len(text), size)]


def embedding_text(chunk: dict, kind: str) -> str:
    if kind == "lines":
        prefix = chunk["page"]
        if chunk["section"]:
            prefix += f" / {chunk['section']}"
        return f"{prefix}: {chunk['text']}"
    return chunk["text"]


class EmbeddingCache:
    def __init__(self, path: Path, model: str, dimensions: int, api_key: str,
                 endpoint: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS embeddings "
                        "(cache_key TEXT PRIMARY KEY, vector BLOB NOT NULL)")
        self.model = model
        self.dimensions = dimensions
        self.api_key = api_key
        self.endpoint = endpoint
        self.calls = 0
        self.new_texts = 0
        self.prompt_tokens = 0
        self.reported_cost = 0.0

    def key(self, text: str) -> str:
        value = json.dumps([self.model, self.dimensions, text], ensure_ascii=False)
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def _fetch(self, texts: list[str]) -> list[np.ndarray]:
        if not self.api_key:
            raise RuntimeError("Для новых эмбеддингов задайте VSELLM_API_KEY в .env")
        body = {"model": self.model, "input": texts, "dimensions": self.dimensions}
        headers = {"Authorization": f"Bearer {self.api_key}",
                   "Content-Type": "application/json", "X-Title": "hw2-step2"}
        for attempt in range(5):
            try:
                response = requests.post(self.endpoint, json=body, headers=headers,
                                         timeout=120)
                if response.status_code in {429, 500, 502, 503, 504}:
                    time.sleep(2 * (attempt + 1))
                    continue
                response.raise_for_status()
                data = response.json()
                rows = sorted(data["data"], key=lambda row: row["index"])
                vectors = [np.asarray(row["embedding"], dtype=np.float32)
                           for row in rows]
                if len(vectors) != len(texts) or any(v.size != self.dimensions for v in vectors):
                    raise ValueError("VseLLM вернул неожиданное число или размер векторов")
                usage = data.get("usage") or {}
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.reported_cost += float(usage.get("cost") or 0)
                self.calls += 1
                self.new_texts += len(texts)
                return vectors
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("VseLLM не ответил после повторных запросов")

    def get_many(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimensions), dtype=np.float32)
        unique = {self.key(text): text for text in texts}
        missing = [text for key, text in unique.items()
                   if self.db.execute("SELECT 1 FROM embeddings WHERE cache_key=?",
                                      (key,)).fetchone() is None]
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            vectors = self._fetch(batch)
            with self.db:
                self.db.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?)",
                                    [(self.key(text), vector.tobytes())
                                     for text, vector in zip(batch, vectors)])
        vectors = []
        for text in texts:
            row = self.db.execute("SELECT vector FROM embeddings WHERE cache_key=?",
                                  (self.key(text),)).fetchone()
            vector = np.frombuffer(row[0], dtype=np.float32)
            if vector.size != self.dimensions:
                raise ValueError("Повреждён кэш эмбеддингов")
            vectors.append(vector)
        matrix = np.stack(vectors)
        lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(lengths == 0):
            raise ValueError("Нулевой эмбеддинг")
        return matrix / lengths


def norm(text: str) -> str:
    words = re.sub(r"\b(a|an|the)\b|[^\w\s]", " ", str(text).lower()).split()
    return " ".join(NUMBERS.get(word, word) for word in words)


def is_gold(chunk: dict, task: dict) -> bool:
    if chunk["page"] != task["page"]:
        return False
    haystack = norm(chunk["text"])
    evidence = norm(task["evidence"]).split()
    answer = norm(task["answer"])
    return bool(answer) and answer in haystack and bool(evidence) and sum(
        word in haystack for word in evidence) >= 0.5 * len(evidence)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


class BM25:
    def __init__(self, texts: list[str]) -> None:
        self.docs = [Counter(tokenize(text)) for text in texts]
        self.lengths = np.asarray([sum(doc.values()) for doc in self.docs])
        self.avg_length = float(np.mean(self.lengths)) or 1.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for doc_id, doc in enumerate(self.docs):
            for term, freq in doc.items():
                self.postings.setdefault(term, []).append((doc_id, freq))

    def search(self, query: str, limit: int = 20) -> list[int]:
        scores: dict[int, float] = {}
        n = len(self.docs)
        for term in set(tokenize(query)):
            postings = self.postings.get(term, [])
            if not postings:
                continue
            idf = math.log(1 + (n - len(postings) + 0.5) / (len(postings) + 0.5))
            for doc_id, freq in postings:
                denominator = freq + 1.5 * (0.25 + 0.75 * self.lengths[doc_id] / self.avg_length)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * freq * 2.5 / denominator
        return sorted(scores, key=lambda i: (-scores[i], i))[:limit]


def rrf(rankings: list[list[int]], limit: int = 20, constant: int = 60) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (constant + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))[:limit]


def collection_name(kind: str, chunks: list[dict], model: str, dimensions: int) -> str:
    digest = hashlib.sha256()
    digest.update(f"{kind}|{model}|{dimensions}".encode())
    for chunk in chunks:
        digest.update(json.dumps(chunk, ensure_ascii=False, sort_keys=True).encode())
    return f"hw2_{kind}_{digest.hexdigest()[:12]}"


def ensure_collection(client: MilvusClient, name: str, chunks: list[dict],
                      vectors: np.ndarray) -> bool:
    """Create a content-addressed collection; leave an existing one intact."""
    if client.has_collection(name):
        actual = int(client.get_collection_stats(name)["row_count"])
        if actual != len(chunks):
            raise RuntimeError(f"Коллекция {name} содержит {actual} строк вместо {len(chunks)}")
        return False
    client.create_collection(collection_name=name, dimension=vectors.shape[1],
                             metric_type="COSINE")
    for start in range(0, len(chunks), 500):
        rows = [{"id": start + offset, "vector": vector.tolist(), **chunk}
                for offset, (chunk, vector) in enumerate(zip(
                    chunks[start:start + 500], vectors[start:start + 500]))]
        client.insert(collection_name=name, data=rows)
    client.flush(collection_name=name)
    return True


def milvus_rankings(client: MilvusClient, name: str, vectors: np.ndarray,
                    limit: int = 20) -> list[list[int]]:
    rankings = []
    for start in range(0, len(vectors), 32):
        hits = client.search(collection_name=name,
                             data=vectors[start:start + 32].tolist(), limit=limit)
        rankings.extend([[int(hit["id"]) for hit in query_hits] for query_hits in hits])
    return rankings


def recall(rankings: list[list[int]], chunks: list[dict], tasks: list[dict],
           k: int) -> float:
    return sum(any(is_gold(chunks[i], task) for i in ranking[:k])
               for ranking, task in zip(rankings, tasks)) / len(tasks)


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/corpus_2026.jsonl")
    parser.add_argument("--questions", type=Path, default=ROOT / "data/fresh_2026.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "step2_results")
    parser.add_argument("--milvus-uri", default=None)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("VSELLM_API_KEY") or os.getenv("OPENROUTER_API_KEY", "")
    model = os.getenv("EMBED_MODEL", "openai/text-embedding-3-small")
    dimensions = int(os.getenv("EMBED_DIMENSIONS", "512"))
    endpoint = os.getenv("VSELLM_EMBED_URL", "https://api.vsellm.ru/api/v1/embeddings")
    args.output.mkdir(parents=True, exist_ok=True)
    corpus, tasks = load_jsonl(args.corpus), load_jsonl(args.questions)
    if not corpus or not tasks:
        raise ValueError("Корпус и вопросы должны быть непустыми")
    chunks_by_kind = {
        "lines": [chunk for page in corpus for chunk in line_chunks(page)],
        "chars": [chunk for page in corpus for chunk in char_chunks(page)],
    }
    client = MilvusClient(uri=args.milvus_uri or os.getenv("MILVUS_URI", "http://localhost:19530"),
                          token=os.getenv("MILVUS_TOKEN", ""))
    # Fail on an unavailable database before making paid embedding requests.
    client.list_collections()
    cache = EmbeddingCache(args.output / "embedding_cache.sqlite3", model,
                           dimensions, api_key, endpoint)
    query_vectors = cache.get_many([task["question"] for task in tasks])
    ks = (1, 3, 5, 10)
    curves: dict[str, dict[int, float]] = {}
    hybrid_rows = []
    collections = {}
    filter_example = None
    gold_coverage = {}
    for kind, chunks in chunks_by_kind.items():
        if not chunks:
            raise ValueError(f"Нарезка {kind} оказалась пустой")
        vectors = cache.get_many([embedding_text(chunk, kind) for chunk in chunks])
        name = collection_name(kind, chunks, model, dimensions)
        ensure_collection(client, name, chunks, vectors)
        collections[kind] = name
        vector_ranks = milvus_rankings(client, name, query_vectors, 20)
        curves[kind] = {k: recall(vector_ranks, chunks, tasks, k) for k in ks}
        gold_coverage[kind] = sum(any(is_gold(chunk, task) for chunk in chunks)
                                  for task in tasks)
        lexical = BM25([embedding_text(chunk, kind) for chunk in chunks])
        word_ranks = [lexical.search(task["question"], 20) for task in tasks]
        hybrid_ranks = [rrf([v, w]) for v, w in zip(vector_ranks, word_ranks)]
        for label, rankings in (("вектор", vector_ranks), ("слова", word_ranks),
                                ("гибрид RRF", hybrid_ranks)):
            hybrid_rows.append([kind, label, *(f"{recall(rankings, chunks, tasks, k):.3f}"
                                                 for k in ks)])
        if kind == "lines":
            page = tasks[0]["page"]
            # JSON quoting also escapes a page title for a Milvus string expression.
            expression = f"page == {json.dumps(page, ensure_ascii=False)}"
            hits = client.search(collection_name=name, data=[query_vectors[0].tolist()],
                                 filter=expression, limit=3,
                                 output_fields=["page", "section", "url", "text"])[0]
            filter_example = {"question": tasks[0]["question"], "filter": expression,
                              "hits": [{"id": hit["id"], "score": hit["distance"],
                                        **hit["entity"]} for hit in hits]}

    fig, ax = plt.subplots(figsize=(7, 4))
    for kind, label in (("lines", "по строкам"), ("chars", "по 400 символов")):
        ax.plot(ks, [100 * curves[kind][k] for k in ks], marker="o", label=label)
    ax.set_xticks(ks)
    ax.set_xlabel("k")
    ax.set_ylabel("recall@k, %")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "recall_at_k.png", dpi=160)
    plt.close(fig)

    best = max(curves["lines"].values())
    chosen_k = next(k for k in ks if curves["lines"][k] >= best - 0.02)
    explanation = (f"Выбрано k={chosen_k}: это минимальное k, при котором recall "
                   "для осмысленной нарезки не дальше двух процентных пунктов "
                   "от лучшего значения среди проверенных k.")
    curve_rows = [[k, f"{curves['lines'][k]:.3f}", f"{curves['chars'][k]:.3f}"]
                  for k in ks]
    report = "\n".join([
        "# Шаг 2. Индекс и качество поиска", "",
        f"Корпус: `{args.corpus}`; вопросов: {len(tasks)}.", "",
        "Осмысленная граница проходит после строки события: она сохраняет факт "
        "целиком, а заголовок раздела прикрепляется к каждому куску.", "",
        f"Кусков: по строкам — {len(chunks_by_kind['lines'])}; "
        f"по 400 символов — {len(chunks_by_kind['chars'])}.", "",
        f"Вопросов с хотя бы одним эталонным куском: "
        f"{gold_coverage['lines']}/{len(tasks)} по строкам; "
        f"{gold_coverage['chars']}/{len(tasks)} по символам.", "",
        "## Recall@k", "", "![Кривая recall@k](recall_at_k.png)", "",
        md_table(["k", "по строкам", "по 400 символов"], curve_rows), "",
        explanation, "", "## Вектор, слова, гибрид", "",
        md_table(["нарезка", "поиск", "recall@1", "recall@3", "recall@5", "recall@10"],
                 hybrid_rows), "", "## Milvus", "",
        f"Коллекции: `{collections['lines']}` и `{collections['chars']}`. "
        "Метаданные: page, section, url, text. Фильтр по page показан в `filter_example.json`.",
        "", "## VseLLM", "",
        f"Модель: `{model}`, размерность: {dimensions}; новых текстов: {cache.new_texts}; "
        f"API-вызовов: {cache.calls}; prompt-токенов по API: {cache.prompt_tokens}; "
        f"цена по API, если возвращена: {cache.reported_cost:.6f}.", "",
    ])
    (args.output / "STEP2_REPORT.md").write_text(report, encoding="utf-8")
    (args.output / "filter_example.json").write_text(
        json.dumps(filter_example, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "metrics.json").write_text(json.dumps({
        "corpus": str(args.corpus), "questions": str(args.questions),
        "n_questions": len(tasks), "collections": collections,
        "chunks": {key: len(value) for key, value in chunks_by_kind.items()},
        "gold_coverage": gold_coverage, "curves": curves,
        "hybrid": hybrid_rows, "chosen_k": chosen_k,
        "embedding_model": model, "dimensions": dimensions,
        "new_embeddings": cache.new_texts, "embedding_api_calls": cache.calls,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Готово: {args.output / 'STEP2_REPORT.md'}")


if __name__ == "__main__":
    main()
