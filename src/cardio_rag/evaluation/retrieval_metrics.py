"""Banc de mesure de la recherche : recall@k, MRR, IC95 bootstrap, comparaison APPARIÉE.

Vérité d'une question = ensemble de (doc_id, pdf_page) acceptables, jamais un chunk_id :
on peut ainsi comparer des chunkings différents sur le même jeu de questions.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

from cardio_rag.rag_contract import check_results

KS = (1, 3, 5, 20)


def load_questions(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text("utf-8").splitlines() if line.strip()]


def first_hit_rank(passages, gold: set[tuple[str, int]]) -> Optional[int]:
    for p in passages:
        if (p.doc_id, p.pdf_page) in gold:
            return p.rank
    return None


def per_question_scores(rank: Optional[int]) -> dict[str, float]:
    s = {f"recall@{k}": float(rank is not None and rank <= k) for k in KS}
    s["MRR"] = 1 / rank if rank else 0.0
    return s


def mean_metrics(ranks: list[Optional[int]]) -> dict[str, float]:
    rows = [per_question_scores(r) for r in ranks]
    return {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}


def bootstrap_ci(values: list[float], b: int = 1000, seed: int = 42) -> tuple[float, float]:
    """IC95 par percentile de la moyenne de `values` (une valeur par question)."""
    rnd = random.Random(seed)
    n = len(values)
    means = sorted(sum(rnd.choice(values) for _ in range(n)) / n for _ in range(b))
    return means[int(0.025 * b)], means[int(0.975 * b) - 1]


def paired_diff(ranks_a, ranks_b, metric: str = "MRR", b: int = 1000, seed: int = 42) -> dict:
    """B - A sur les MÊMES questions. Si l'IC95 contient 0 : on ne peut pas conclure."""
    d = [
        per_question_scores(rb)[metric] - per_question_scores(ra)[metric]
        for ra, rb in zip(ranks_a, ranks_b)
    ]
    lo, hi = bootstrap_ci(d, b, seed)
    return {
        "metric": metric,
        "diff": sum(d) / len(d),
        "IC95": (lo, hi),
        "conclusive": not (lo <= 0 <= hi),
    }


def evaluate_retriever(
    retriever, questions: list[dict], k: int = 20, b: int = 1000, seed: int = 42
) -> dict:
    qs = [q for q in questions if q.get("gold")]  # hors corpus : mesuré côté refus
    ranks, rows = [], []
    for q in qs:
        ps = retriever.retrieve(q["question"], k)
        check_results(ps, k)
        gold = {(g["doc_id"], g["pdf_page"]) for g in q["gold"]}
        r = first_hit_rank(ps, gold)
        ranks.append(r)
        rows.append({"id": q["id"], "rank": r, "top3": [(p.doc_id, p.pdf_page) for p in ps[:3]]})
    summary = mean_metrics(ranks)
    for key in ("recall@5", "recall@20", "MRR"):
        summary[f"IC95_{key}"] = bootstrap_ci([per_question_scores(r)[key] for r in ranks], b, seed)
    return {"n_questions": len(qs), "summary": summary, "ranks": ranks, "per_question": rows}
