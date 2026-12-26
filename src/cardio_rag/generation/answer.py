"""Interface de génération. Le LLM se branche plus tard ; les règles du contrat sont déjà là.

Règles (décisions du projet, voir 02_contexte_rag_cardio.md §4) :
- phrase de malade -> message de sécurité affiché EN PLUS de la réponse, jamais à la place ;
- aucun passage -> NON_DISPONIBLE, sans appeler le LLM ;
- citations au format [S1], [S2]... qui renvoient à (doc_id, pdf_page) ;
- patient_context : réservé au futur module ECG (hors périmètre), doit rester None pour l'instant.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from cardio_rag.generation import safety
from cardio_rag.rag_contract import Passage

REFUSAL = "NON_DISPONIBLE"

SYSTEM_PROMPT = (
    "Tu es un assistant de documentation en cardiologie. Réponds en français, UNIQUEMENT à partir "
    "des sources fournies. Cite chaque affirmation avec [S1], [S2]... "
    "Chaque phrase doit porter une citation. N'ajoute aucune conclusion ni restriction "
    "(« seulement », « uniquement ») absente des sources. "
    "Utilise une recommandation seulement si elle vise le type de patient de la question, "
    "ou tous les patients. "
    f"Si les sources ne permettent pas de répondre, réponds exactement : {REFUSAL}"
)


# Le modèle n'écrit pas toujours [S1] : on a observé 【S1】, [ S1 ] et [**S1**].
_CITATION_GROUP = re.compile(r"[\[【][\s*]*(S\d+(?:[\s*]*(?:[,;]|et|and)?[\s*]*S\d+)*)[\s*]*[\]】]")

# Caractères invisibles (espace de largeur nulle...) : on a observé [<U+200B>S3], non reconnu.
_INVISIBLE = re.compile("[\u200b-\u200d\u2060\ufeff]")


def normalize_citations(text: str) -> str:
    """Ramène les variantes de citation au format [S1], et [S1, S2] à [S1][S2]."""

    def rewrite(match: re.Match) -> str:
        return "".join(f"[{s}]" for s in re.findall(r"S\d+", match.group(1)))

    return _CITATION_GROUP.sub(rewrite, _INVISIBLE.sub("", text))


@dataclass
class Answer:
    text: str
    sources: list[Passage] = field(default_factory=list)
    alert: str | None = None  # safety.URGENCE ou safety.AVIS_MEDICAL

    @property
    def refused(self) -> bool:
        return self.text.strip() == REFUSAL

    @property
    def notice(self) -> str | None:
        """Message de sécurité à afficher au-dessus de la réponse, ou None."""
        return safety.MESSAGES[self.alert] if self.alert else None

    def cited(self) -> list[tuple[str, int]]:
        """(doc_id, pdf_page) réellement cités : base de l'exactitude des citations."""
        idx = {int(n) for n in re.findall(r"\[S(\d+)\]", normalize_citations(self.text))}
        return [
            (self.sources[i - 1].doc_id, self.sources[i - 1].pdf_page)
            for i in sorted(idx)
            if 1 <= i <= len(self.sources)
        ]


def build_user_prompt(question: str, passages: list[Passage]) -> str:
    blocks = [
        f"[S{i}] ({p.doc_id}, page PDF {p.pdf_page})\n{p.text}" for i, p in enumerate(passages, 1)
    ]
    return "SOURCES :\n\n" + "\n\n".join(blocks) + f"\n\nQUESTION : {question}"


def answer(question: str, retriever, llm=None, k: int = 5, patient_context=None) -> Answer:
    if patient_context is not None:
        raise NotImplementedError("Module ECG hors périmètre : interface réservée.")
    alert = safety.detect(question)
    passages = retriever.retrieve(question, k)
    if not passages or llm is None:
        return Answer(REFUSAL, passages, alert)
    return Answer(llm(SYSTEM_PROMPT, build_user_prompt(question, passages)), passages, alert)
