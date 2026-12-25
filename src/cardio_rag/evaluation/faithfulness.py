"""Fidélité : chaque phrase est-elle soutenue par les passages qu'elle cite ?

Une citation présente ne prouve rien : la phrase peut appliquer la règle d'un autre type de
patient. Le jugement est HUMAIN et à l'aveugle : on note des phrases mélangées, sans savoir quel
prompt les a écrites. Une phrase identique dans deux versions n'est notée qu'une fois.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

from cardio_rag.evaluation.retrieval_metrics import bootstrap_ci
from cardio_rag.generation.answer import REFUSAL, Answer, normalize_citations
from cardio_rag.rag_contract import Passage


def split_sentences(text: str) -> list[str]:
    """Découpage simple en phrases : un indicateur, pas une analyse linguistique."""
    text = normalize_citations(text)
    text = re.sub(r"([.!?])\s*((?:\[S\d+\]\s*)+)", r" \2\1 ", text)  # citation après le point
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý«*-])|\n+", text)
    return [p.strip() for p in parts if len(re.findall(r"\w+", p)) >= 4]


@dataclass(frozen=True)
class Item:
    """Une phrase à noter, avec les passages qu'elle cite."""

    question: str
    sentence: str
    passages: tuple[tuple[int, Passage], ...]  # (numéro de source, passage)

    @property
    def key(self) -> str:
        """Dépend aussi du texte des passages : si la recherche change, il faut renoter."""
        blob = "\n".join([self.question, self.sentence, *(p.text for _, p in self.passages)])
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def items(question: str, ans: Answer) -> list[Item]:
    if REFUSAL in ans.text:
        return []
    out = []
    for sentence in split_sentences(ans.text):
        numbers = sorted({int(n) for n in re.findall(r"\[S(\d+)\]", sentence)})
        cited = tuple((n, ans.sources[n - 1]) for n in numbers if 1 <= n <= len(ans.sources))
        out.append(Item(question, sentence, cited))
    return out


def to_review(all_items: list[Item], notes: dict[str, bool], seed: int = 42) -> list[Item]:
    """Phrases restant à noter, sans doublon et mélangées. Sans passage cité : rien à noter."""
    unique = {i.key: i for i in all_items if i.passages and i.key not in notes}
    todo = [unique[k] for k in sorted(unique)]
    random.Random(seed).shuffle(todo)
    return todo


def unsupported_share(sentences: list[Item], notes: dict[str, bool]) -> float | None:
    """Part des phrases non soutenues. Une phrase sans passage cité compte comme non soutenue."""
    if not sentences:
        return None
    return sum(not (i.passages and notes[i.key]) for i in sentences) / len(sentences)


def compare(old: list[list[Item]], new: list[list[Item]], notes: dict[str, bool]) -> dict | None:
    """Écart apparié (nouveau - ancien), sur les questions où les DEUX versions ont répondu."""
    pairs = [
        (unsupported_share(a, notes), unsupported_share(b, notes))
        for a, b in zip(old, new, strict=True)
        if a and b
    ]
    if not pairs:
        return None
    diffs = [b - a for a, b in pairs]
    lo, hi = bootstrap_ci(diffs)
    return {
        "n": len(pairs),
        "old": sum(a for a, _ in pairs) / len(pairs),
        "new": sum(b for _, b in pairs) / len(pairs),
        "IC95": (lo, hi),
        "conclusive": not (lo <= 0 <= hi),
    }
