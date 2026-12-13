"""Offline study of the evaluation data: EDA, k-nearest neighbours and an XGBoost re-ranker.

Run from the project root::

    python -m documind.evaluation.analysis --out analysis_output

Needs ``matplotlib`` and ``xgboost`` (not required by the application itself).
Writes figures as PNG files and every number to ``results.json``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xgboost as xgb  # noqa: E402

from documind.config import load_settings  # noqa: E402
from documind.ingestion.chunker import chunk_pages  # noqa: E402
from documind.ingestion.embedder import get_embedder  # noqa: E402
from documind.ingestion.loader import load_document  # noqa: E402
from documind.retrieval.bm25 import BM25  # noqa: E402
from documind.retrieval.inverted_index import InvertedIndex  # noqa: E402
from documind.retrieval.tokenizer import tokenize  # noqa: E402
from documind.retrieval.vector_store import VectorStore  # noqa: E402

from .benchmark import SAMPLE_DOCS, load_dataset, scaling_benchmark  # noqa: E402

SHORT = {
    "data_structures_notes.txt": "Data Structures",
    "algorithms_notes.txt": "Algorithms",
    "ai_retrieval_notes.txt": "AI Retrieval",
}
FEATURES = ["bm25", "cosine", "word_overlap", "chunk_words"]
NAVY, MAROON, GREEN = "#1f3a5f", "#7b1e2b", "#3f7d5a"


def _save(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / name, dpi=180)
    plt.close(fig)


def _bar(out: Path, name: str, labels, values, ylabel: str, title: str, color=NAVY) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.bar(labels, values, color=color)
    ax.bar_label(bars, fmt="%g")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.margins(y=0.15)
    _save(fig, out, name)


def _heatmap(out: Path, name: str, matrix, xlabels, ylabels, title: str, fmt="{:.2f}") -> None:
    fig, ax = plt.subplots(figsize=(7, 5.4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=45, ha="right")
    ax.set_yticks(range(len(ylabels)), ylabels)
    high = float(np.max(matrix))
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            colour = "white" if matrix[i, j] > 0.6 * high else "black"
            ax.text(j, i, fmt.format(matrix[i, j]), ha="center", va="center",
                    color=colour, fontsize=7)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, shrink=0.8)
    _save(fig, out, name)


def _ranking_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    """``scores`` and ``labels`` are (questions, chunks) matrices."""
    ranks = []
    for row_scores, row_labels in zip(scores, labels, strict=True):
        order = np.argsort(-row_scores, kind="stable")
        ranks.append(next(r for r, idx in enumerate(order, 1) if row_labels[idx]))
    return {
        "recall@1": float(np.mean([r <= 1 for r in ranks])),
        "recall@3": float(np.mean([r <= 3 for r in ranks])),
        "mrr": float(np.mean([1 / r for r in ranks])),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("analysis_output"))
    args = parser.parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    settings = load_settings()
    embedder = get_embedder(settings.embedding_model, settings.embedding_backend)
    results: dict = {"embedder": embedder.name}

    # ---- data -------------------------------------------------------------
    pages, chunks = [], []
    for name in SHORT:
        doc_pages = load_document(name, (SAMPLE_DOCS / name).read_bytes())
        pages.extend(doc_pages)
        chunks.extend((name, page, text) for page, text in chunk_pages(doc_pages, 60, 15))
    examples = load_dataset()
    chunk_vecs = embedder.embed([c[2] for c in chunks])
    question_vecs = embedder.embed([e.question for e in examples])
    page_vecs = embedder.embed([p.text for p in pages])

    results["documents"] = [
        {
            "name": name,
            "pages": sum(p.doc_name == name for p in pages),
            "words": sum(len(p.text.split()) for p in pages if p.doc_name == name),
            "chunks": sum(c[0] == name for c in chunks),
            "questions": sum(e.doc == name for e in examples),
        }
        for name in SHORT
    ]
    docs = results["documents"]
    labels = [SHORT[d["name"]] for d in docs]

    # ---- exploratory data analysis ---------------------------------------
    _bar(out, "count_questions.png", labels, [d["questions"] for d in docs],
         "Questions", "Count plot: evaluation questions per document")
    _bar(out, "count_chunks.png", labels, [d["chunks"] for d in docs],
         "Chunks", "Count plot: chunks per document", MAROON)

    words = Counter(t for p in pages for t in tokenize(p.text) if len(t) > 2)
    top = words.most_common(15)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh([w for w, _ in top][::-1], [n for _, n in top][::-1], color=GREEN)
    ax.set_xlabel("Occurrences")
    ax.set_title("15 most frequent terms after tokenization")
    _save(fig, out, "top_terms.png")
    results["vocabulary"] = len(words)

    page_labels = [f"{SHORT[p.doc_name]} p{p.page}" for p in pages]
    _heatmap(out, "heatmap_pages.png", page_vecs @ page_vecs.T, page_labels, page_labels,
             "Heat map: cosine similarity between pages")

    # ---- k-nearest neighbours --------------------------------------------
    store = VectorStore(chunk_vecs.shape[1])
    store.add(list(range(len(chunks))), chunk_vecs)
    knn = []
    for k in (1, 3, 5):
        correct_doc = found_page = 0
        for example, vec in zip(examples, question_vecs, strict=True):
            hits = store.search(vec, k)
            votes = Counter()
            for idx, sim in hits:
                votes[chunks[idx][0]] += sim  # similarity-weighted vote
            correct_doc += votes.most_common(1)[0][0] == example.doc
            found_page += any(chunks[i][:2] == (example.doc, example.page) for i, _ in hits)
        knn.append({"k": k, "document_accuracy": correct_doc / len(examples),
                    "page_recall": found_page / len(examples)})
    results["knn"] = knn

    # ---- XGBoost re-ranker ------------------------------------------------
    index = InvertedIndex()
    for i, (_, _, text) in enumerate(chunks):
        index.add_document(i, tokenize(text))
    bm25 = BM25(index)
    n_q, n_c = len(examples), len(chunks)
    features = np.zeros((n_q, n_c, len(FEATURES)), dtype=np.float32)
    target = np.zeros((n_q, n_c), dtype=np.int32)
    for q, example in enumerate(examples):
        query = tokenize(example.question)
        scores = bm25.score(query)
        for c, (doc, page, text) in enumerate(chunks):
            overlap = len(set(query) & set(tokenize(text))) / max(len(set(query)), 1)
            features[q, c] = (scores.get(c, 0.0), float(question_vecs[q] @ chunk_vecs[c]),
                              overlap, len(text.split()))
            target[q, c] = int((doc, page) == (example.doc, example.page))

    predictions = np.zeros((n_q, n_c))
    importance = np.zeros(len(FEATURES))
    positives = int(target.sum())
    for held_out in range(n_q):  # leave one question out
        train = [q for q in range(n_q) if q != held_out]
        model = xgb.XGBClassifier(
            n_estimators=60, max_depth=3, learning_rate=0.1, eval_metric="logloss",
            scale_pos_weight=(n_q * n_c - positives) / positives, random_state=0, n_jobs=1,
        )
        model.fit(features[train].reshape(-1, len(FEATURES)), target[train].ravel())
        predictions[held_out] = model.predict_proba(features[held_out])[:, 1]
        importance += model.feature_importances_
    importance /= n_q

    results["pairs"] = {"total": n_q * n_c, "positive": positives}
    results["rerank"] = {
        "BM25": _ranking_metrics(features[:, :, 0], target),
        "KNN (cosine)": _ranking_metrics(features[:, :, 1], target),
        "XGBoost": _ranking_metrics(predictions, target),
    }
    results["importance"] = dict(zip(FEATURES, map(float, importance), strict=True))

    table = np.column_stack([features.reshape(-1, len(FEATURES)), target.ravel()])
    names = [*FEATURES, "relevant"]
    _heatmap(out, "heatmap_features.png", np.corrcoef(table, rowvar=False), names, names,
             "Heat map: correlation between re-ranker features")
    _bar(out, "importance.png", FEATURES, [round(float(v), 3) for v in importance],
         "Mean importance", "XGBoost feature importance", MAROON)

    modes = list(results["rerank"])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(modes))
    for offset, (metric, colour) in enumerate((("recall@1", NAVY), ("mrr", GREEN))):
        bars = ax.bar(x + offset * 0.38 - 0.19, [results["rerank"][m][metric] for m in modes],
                      0.38, label=metric, color=colour)
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, modes)
    ax.set_ylim(0, 1.18)
    ax.legend(loc="upper right", ncol=2)
    ax.set_title("Ranking quality by method")
    _save(fig, out, "ranking.png")

    # ---- speed ------------------------------------------------------------
    scaling = scaling_benchmark([1_000, 10_000, 50_000])
    results["scaling"] = scaling
    if scaling[0]["faiss_ms"] is not None:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        sizes = [f"{r['n']:,}" for r in scaling]
        ax.plot(sizes, [r["custom_ms"] for r in scaling], "o-", color=MAROON, label="Custom store")
        ax.plot(sizes, [r["faiss_ms"] for r in scaling], "o-", color=NAVY, label="FAISS")
        ax.set_xlabel("Stored vectors")
        ax.set_ylabel("Mean search time (ms)")
        ax.set_title("Exact top-10 search latency")
        ax.legend()
        _save(fig, out, "scaling.png")

    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
