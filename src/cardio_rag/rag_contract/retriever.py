"""Interface Retriever + FakeRetriever pour développer la génération sans attendre l'indexation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol, runtime_checkable

from .passage import Passage


@runtime_checkable
class Retriever(Protocol):
    def retrieve(self, question: str, k: int) -> list[Passage]:
        """Renvoie au plus k passages, triés par score décroissant, rank = 1..n.

        Liste vide autorisée (rien de pertinent) : la génération doit alors refuser.
        """
        ...


def check_results(passages: list[Passage], k: int) -> None:
    """Vérifie les règles du contrat qu'un passage seul ne peut pas vérifier."""
    assert len(passages) <= k, f"{len(passages)} passages > k={k}"
    assert [p.rank for p in passages] == list(range(1, len(passages) + 1)), "rank doit valoir 1..n"
    scores = [p.score for p in passages]
    assert scores == sorted(scores, reverse=True), "scores non décroissants"
    ids = [p.chunk_id for p in passages]
    assert len(ids) == len(set(ids)), "chunk_id en double"


_WORD = re.compile(r"[a-zà-ÿ0-9]+")


def _tokens(s: str) -> set[str]:
    return {w for w in _WORD.findall(s.lower()) if len(w) > 2}


class FakeRetriever:
    """Lit des passages FICTIFS en JSON et les classe par mots communs avec la question.

    Déterministe (égalités départagées par chunk_id). Aucun mot commun -> passage exclu,
    ce qui permet de tester le chemin de refus.
    """

    def __init__(self, fixtures: str | Path):
        raw = json.loads(Path(fixtures).read_text(encoding="utf-8"))
        self._items = [{k: v for k, v in d.items() if k not in ("score", "rank")} for d in raw]

    def retrieve(self, question: str, k: int) -> list[Passage]:
        if k < 1:
            raise ValueError("k doit être >= 1")
        q = _tokens(question)
        scored = []
        for d in self._items:
            overlap = len(q & _tokens(d["text"] + " " + (d.get("section") or "")))
            if overlap:
                scored.append((overlap / max(len(q), 1), d))
        scored.sort(key=lambda t: (-t[0], t[1]["chunk_id"]))
        return [
            Passage(**d, score=round(s, 4), rank=i) for i, (s, d) in enumerate(scored[:k], start=1)
        ]
