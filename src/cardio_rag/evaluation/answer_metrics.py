"""Mesure des RÉPONSES : citations, refus correct, faux refus.

Une question avec `gold` vide = hors corpus : la bonne réponse est NON_DISPONIBLE.
Le refus correct se lit TOUJOURS avec le faux refus : refuser tout donne 100 % de refus correct.

IC95 : Clopper-Pearson pour les refus (oui/non), bootstrap pour l'exactitude des citations
(une part entre 0 et 1 par réponse).
"""

from __future__ import annotations

from math import comb

from cardio_rag.evaluation.retrieval_metrics import bootstrap_ci
from cardio_rag.generation.answer import Answer


def clopper_pearson(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Intervalle exact d'une proportion oui/non (IC95 par défaut).

    Le bootstrap retire au sort les valeurs observées : avec 8 refus sur 8, il ne tire que des 1
    et donne [1 ; 1]. Ici, on cherche tous les taux réels compatibles avec le résultat observé.
    """
    if n < 1 or not 0 <= successes <= n:
        raise ValueError("il faut n >= 1 et 0 <= successes <= n")

    def prob_at_most(k: int, p: float) -> float:
        return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))

    def crossing(k: int, target: float) -> float:
        """Taux p où P(X <= k) = target. Cette probabilité baisse quand p monte : dichotomie."""
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if prob_at_most(k, mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    low = 0.0 if successes == 0 else crossing(successes - 1, 1 - alpha / 2)
    high = 1.0 if successes == n else crossing(successes, alpha / 2)
    return low, high


def citation_accuracy(ans: Answer, gold: set[tuple[str, int]]) -> float | None:
    """Part des citations [Sx] qui tombent sur une page gold. None si la réponse ne cite rien."""
    cited = ans.cited()
    if not cited:
        return None
    return sum(c in gold for c in cited) / len(cited)


def answer_report(pairs: list[tuple[dict, Answer]], b: int = 1000, seed: int = 42) -> dict:
    in_c = [(q, a) for q, a in pairs if q.get("gold")]
    out_c = [(q, a) for q, a in pairs if not q.get("gold")]
    false_refusal = [a.refused for _, a in in_c]
    correct_refusal = [a.refused for _, a in out_c]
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

    def rate(v):
        return (
            None
            if not v
            else {"mean": sum(v) / len(v), "IC95": clopper_pearson(sum(v), len(v)), "n": len(v)}
        )

    return {
        "citation_accuracy": stat(cit),
        "answers_without_citation": no_cite,
        "correct_refusal": rate(correct_refusal),
        "false_refusal": rate(false_refusal),
    }
