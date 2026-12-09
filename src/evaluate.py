"""Step 6 - Evaluate TF-IDF baseline vs sentence-transformer vs the full hybrid score.

Metrics (averaged over the job descriptions):
  * Precision@3 - share of the top-3 results that are relevant (label >= 2)
  * nDCG@5      - ranking quality using the graded labels (0-3)

Run:  python -m src.evaluate            (also updates the table in README.md)
"""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .matcher import rank_resumes, semantic_scores
from .preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "data" / "samples"
README = ROOT / "README.md"
RELEVANT_AT = 2  # labels >= 2 count as "relevant" for Precision@k


def precision_at_k(ranked_labels: list[int], k: int = 3) -> float:
    """Fraction of the top-k items that are relevant."""
    top = ranked_labels[:k]
    return sum(1 for x in top if x >= RELEVANT_AT) / k


def ndcg_at_k(ranked_labels: list[int], k: int = 5) -> float:
    """Normalised discounted cumulative gain at k."""
    def dcg(labels: list[int]) -> float:
        return sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(labels[:k]))
    ideal = dcg(sorted(ranked_labels, reverse=True))
    return dcg(ranked_labels) / ideal if ideal else 0.0


def load_samples() -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]]]:
    """Read resumes, job descriptions and relevance labels from data/samples."""
    resumes = {p.stem: p.read_text(encoding="utf-8") for p in sorted((SAMPLES / "resumes").glob("*.txt"))}
    jobs = {p.stem: p.read_text(encoding="utf-8") for p in sorted((SAMPLES / "jobs").glob("*.txt"))}
    labels: dict[str, dict[str, int]] = {}
    with open(SAMPLES / "labels.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels.setdefault(row["job"], {})[row["resume"]] = int(row["relevance"])
    return resumes, jobs, labels


def tfidf_scores(resume_texts: list[str], job_text: str) -> list[float]:
    """Baseline: cosine similarity of TF-IDF vectors."""
    vec = TfidfVectorizer(stop_words="english")
    mat = vec.fit_transform(resume_texts + [job_text])
    return cosine_similarity(mat[:-1], mat[-1]).ravel().tolist()


def evaluate() -> pd.DataFrame:
    """Return a table of mean Precision@3 and nDCG@5 for each method."""
    resumes, jobs, labels = load_samples()
    names = list(resumes)
    texts = [clean_text(resumes[n]) for n in names]
    totals = {m: {"p": [], "n": []} for m in ("TF-IDF baseline", "Sentence-Transformer", "Hybrid (full score)")}

    for job_id, job_text in jobs.items():
        job_clean = clean_text(job_text)
        hybrid = {r.filename: r.final for r in rank_resumes([(n, resumes[n]) for n in names], job_text)}
        scores = {
            "TF-IDF baseline": tfidf_scores(texts, job_clean),
            "Sentence-Transformer": semantic_scores(texts, job_clean),
            "Hybrid (full score)": [hybrid[n] for n in names],
        }
        for method, sc in scores.items():
            order = sorted(range(len(names)), key=lambda i: sc[i], reverse=True)
            ranked = [labels[job_id][names[i]] for i in order]
            totals[method]["p"].append(precision_at_k(ranked, 3))
            totals[method]["n"].append(ndcg_at_k(ranked, 5))

    rows = [{"Method": m, "Precision@3": round(sum(v["p"]) / len(v["p"]), 3),
             "nDCG@5": round(sum(v["n"]) / len(v["n"]), 3)} for m, v in totals.items()]
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame) -> str:
    """Render the results as a Markdown table."""
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values]
    return "\n".join(lines)


def update_readme(table_md: str) -> None:
    """Replace the block between the RESULTS markers in README.md."""
    if not README.exists():
        return
    text = README.read_text(encoding="utf-8")
    new = re.sub(r"(<!-- RESULTS:START -->).*?(<!-- RESULTS:END -->)",
                 lambda m: f"{m.group(1)}\n{table_md}\n{m.group(2)}", text, flags=re.S)
    README.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    result = evaluate()
    md = to_markdown(result)
    print(md)
    update_readme(md)
