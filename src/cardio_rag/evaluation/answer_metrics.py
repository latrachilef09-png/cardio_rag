"""Mesure des RÉPONSES : citations, refus correct, faux refus.

Une question avec `gold` vide = hors corpus : la bonne réponse est NON_DISPONIBLE.
Le refus correct se lit TOUJOURS avec le faux refus : refuser tout donne 100 % de refus correct.
"""

from __future__ import annotations

from cardio_rag.evaluation.retrieval_metrics import bootstrap_ci
from cardio_rag.generation.answer import Answer


def citation_accuracy(ans: Answer, gold: set[tuple[str, int]]) -> float | None:
    """Part des citations [Sx] qui tombent sur une page gold. None si la réponse ne cite rien."""
    cited = ans.cited()
    if not cited:
        return None
    return sum(c in gold for c in cited) / len(cited)


def answer_report(pairs: list[tuple[dict, Answer]], b: int = 1000, seed: int = 42) -> dict:
    in_c = [(q, a) for q, a in pairs if q.get("gold")]
    out_c = [(q, a) for q, a in pairs if not q.get("gold")]
    false_refusal = [float(a.refused) for _, a in in_c]
    correct_refusal = [float(a.refused) for _, a in out_c]
    cit = [
        x
        for q, a in in_c
        if not a.refused
        if (x := citation_accuracy(a, {(g["doc_id"], g["pdf_page"]) for g in q["gold"]}))
        is not None
    ]
    no_cite = sum(1 for _, a in in_c if not a.refused and not a.cited())

    def stat(v):
        return (
            None
            if not v
            else {"mean": sum(v) / len(v), "IC95": bootstrap_ci(v, b, seed), "n": len(v)}
        )

    return {
        "citation_accuracy": stat(cit),
        "answers_without_citation": no_cite,
        "correct_refusal": stat(correct_refusal),
        "false_refusal": stat(false_refusal),
    }
