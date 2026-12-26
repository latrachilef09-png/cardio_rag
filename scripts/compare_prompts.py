"""Compare deux prompts sur les mêmes questions et les MÊMES passages réels (ACS 2023).

    python scripts/compare_prompts.py --recherche-seule   # traduction + recherche, sans réponses
    python scripts/compare_prompts.py                     # comparaison complète
    python scripts/compare_prompts.py --fidelite          # noter les phrases, à l'aveugle

Par défaut, seules les questions de RÉGLAGE (split = dev) sont utilisées. Garder --jeu test pour la
mesure finale : un prompt réglé sur le jeu de test donnerait un résultat trop beau.

Recherche PROVISOIRE : le modèle traduit la question en anglais, puis BM25 cherche dans le PDF
local. Elle sert à tester la génération ; elle n'est pas la recherche finale du projet.

Le PDF, le cache et le rapport restent en local : data/raw/, cache/ et data/evaluation/results/
sont ignorés par Git. Ne pas publier le rapport, il cite la recommandation.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pymupdf

from cardio_rag.evaluation.answer_metrics import answer_report
from cardio_rag.evaluation.faithfulness import compare, items, split_sentences, to_review
from cardio_rag.evaluation.retrieval_metrics import (
    bootstrap_ci,
    evaluate_retriever,
    load_questions,
)
from cardio_rag.generation.answer import REFUSAL, Answer, answer
from cardio_rag.generation.llm import GroqLLM
from cardio_rag.rag_contract import Passage, make_chunk_id, make_doc_version
from cardio_rag.utils.text import strip_download_stamp

ROOT = Path(__file__).resolve().parents[1]
DOC_ID = "acs_2023"
SIZE, OVERLAP, K = 1200, 200, 5

BASE = (
    "Tu es un assistant de documentation en cardiologie. Réponds en français, UNIQUEMENT à partir "
    "des sources fournies. Cite chaque affirmation avec [S1], [S2]... "
)
FIN = f"Si les sources ne permettent pas de répondre, réponds exactement : {REFUSAL}"
REGLES_V2 = (
    "Chaque phrase doit porter une citation. N'ajoute aucune conclusion ni restriction "
    "(« seulement », « uniquement ») absente des sources. "
)
# v3 = v2 + UNE règle. C'est le prompt utilisé par answer(). Gain sur la fidélité non démontré.
REGLE_PATIENT = (
    "Utilise une recommandation seulement si elle vise le type de patient de la question, "
    "ou tous les patients. "
)
PROMPTS = {
    "v1": BASE + FIN,
    "v2": BASE + REGLES_V2 + FIN,
    "v3": BASE + REGLES_V2 + REGLE_PATIENT + FIN,
}
OLD, NEW = "v2", "v3"
RESULTS = ROOT / "data" / "evaluation" / "results"
TRADUCTION = (
    "Translate this French cardiology question into one English search query for a clinical "
    "guideline. Write abbreviations in full and keep the English abbreviation too. "
    "Do not answer the question. Output only the query."
)

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and are as at be by for from how in is it of on or should the to what when which with "
    "patient patients recommended recommendation recommendations".split()
)


def tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if len(w) > 1 and w not in _STOP]


def load_chunks(pdf: Path) -> list[dict]:
    """Découpe chaque page en morceaux fixes et s'arrête avant la bibliographie."""
    from verify_corpus import calculate_content_sha256

    with pymupdf.open(pdf) as document:
        raw = [page.get_text() for page in document]
    version = make_doc_version(calculate_content_sha256(raw))
    chunks = []
    for page, text in enumerate(map(strip_download_stamp, raw), start=1):
        refs = re.search(r"^\s*(?:\d+\.\s*)?References\s*$", text, re.M)
        is_bibliography = refs is not None and page > len(raw) / 2
        if is_bibliography:
            text = text[: refs.start()]
        for start in range(0, len(text), SIZE - OVERLAP):
            part = text[start : start + SIZE]
            if part.strip():
                chunks.append(
                    {
                        "chunk_id": make_chunk_id(DOC_ID, version, page, start),
                        "doc_id": DOC_ID,
                        "doc_version": version,
                        "pdf_page": page,
                        "char_start": start,
                        "text": part,
                    }
                )
        if is_bibliography:
            break
    return chunks


class TranslatedBM25:
    """Question française -> requête anglaise (mise en cache) -> BM25."""

    def __init__(self, chunks: list[dict], translate, k1: float = 1.5, b: float = 0.75):
        self.chunks, self.translate, self.k1, self.b = chunks, translate, k1, b
        self.tf = [Counter(tokens(c["text"])) for c in chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(w for t in self.tf for w in t)
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def _score(self, query: list[str], i: int) -> float:
        norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
        tf = self.tf[i]
        return sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in query if w in tf)

    def retrieve(self, question: str, k: int) -> list[Passage]:
        query = sorted(set(tokens(self.translate(question))))
        scored = [(self._score(query, i), c) for i, c in enumerate(self.chunks)]
        scored = sorted((t for t in scored if t[0] > 0), key=lambda t: (-t[0], t[1]["chunk_id"]))
        return [Passage(**c, score=round(s, 6), rank=r) for r, (s, c) in enumerate(scored[:k], 1)]


class Paced:
    """Attend après chaque appel réel, pour respecter la limite de tokens par minute de Groq."""

    def __init__(self, llm, pause: float):
        self.llm, self.pause = llm, pause

    def __call__(self, system: str, user: str) -> str:
        before = self.llm.calls
        text = self.llm(system, user)
        if self.llm.calls > before:
            time.sleep(self.pause)
        return text


def uncited_share(text: str) -> float:
    """Part des phrases sans [Sx]. Découpage simple : un indicateur, pas une preuve."""
    sentences = split_sentences(text)
    if not sentences:
        return 0.0
    return sum(not re.search(r"\[S\d+\]", s) for s in sentences) / len(sentences)


def fmt(stat: dict | None) -> str:
    if stat is None:
        return "—"
    lo, hi = stat["IC95"]
    return f"{stat['mean']:.2f} [{lo:.2f} ; {hi:.2f}] (n={stat['n']})"


def summary(questions: list[dict], answers: dict[str, list[Answer]]) -> str:
    reports = {v: answer_report(list(zip(questions, a))) for v, a in answers.items()}
    rows = [
        ("Refus correct (hors corpus)", "correct_refusal"),
        ("Faux refus (questions ACS)", "false_refusal"),
        ("Exactitude des citations", "citation_accuracy"),
    ]
    lines = [f"| Mesure, avec IC95 | {OLD} | {NEW} |", "|---|---|---|"]
    lines += [f"| {t} | {fmt(reports[OLD][k])} | {fmt(reports[NEW][k])} |" for t, k in rows]
    mixed = {v: sum(REFUSAL in x.text and not x.refused for x in a) for v, a in answers.items()}
    lines.append(f"| Réponses mêlant texte et refus | {mixed[OLD]} | {mixed[NEW]} |")
    both = [
        (uncited_share(a.text), uncited_share(b.text))
        for q, a, b in zip(questions, answers[OLD], answers[NEW])
        if q["gold"] and REFUSAL not in a.text and REFUSAL not in b.text
    ]
    if both:
        m1, m2 = (sum(p[i] for p in both) / len(both) for i in (0, 1))
        lines.append(f"| Phrases sans citation (n={len(both)}) | {m1:.2f} | {m2:.2f} |")
        lo, hi = bootstrap_ci([b - a for a, b in both])
        verdict = "non concluant" if lo <= 0 <= hi else "différence nette sur ces questions"
        gap = f"{NEW} - {OLD} : IC95 [{lo:.2f} ; {hi:.2f}], {verdict}."
        lines.append(f"\nPhrases sans citation, {gap}")
    return "\n".join(lines)


def details(questions: list[dict], answers: dict[str, list[Answer]]) -> str:
    out = ["\n## À lire à la main : chaque phrase est-elle soutenue par un passage ?"]
    for q, a, b in zip(questions, answers[OLD], answers[NEW]):
        gold = {(g["doc_id"], g["pdf_page"]) for g in q["gold"]}
        found = any((p.doc_id, p.pdf_page) in gold for p in a.sources)
        state = "hors corpus" if not gold else ("page trouvée" if found else "PAGE NON TROUVÉE")
        out.append(f"\n### {q['id']} : {q['question']} ({state})")
        out.append(f"\n**Attendu :** {q['answer']}")
        out.append(f"\n**{OLD} :** {a.text}\n\n**{NEW} :** {b.text}\n")
        for i, p in enumerate(a.sources, 1):
            out.append(f"- [S{i}] p.{p.pdf_page} : {' '.join(p.text.split())}")
    return "\n".join(out)


def review(questions: list[dict], answers: dict[str, list[Answer]], path: Path, ask=input) -> str:
    """Note chaque phrase (o/n) sans montrer le prompt. Sauvegarde après chaque note."""
    split = {
        v: [items(q["question"], a) for q, a in zip(questions, answers[v]) if q["gold"]]
        for v in (OLD, NEW)
    }
    notes = json.loads(path.read_text("utf-8")) if path.exists() else {}
    todo = to_review([i for v in split.values() for sentences in v for i in sentences], notes)
    for n, item in enumerate(todo, 1):
        print(f"\n{'=' * 80}\nPhrase {n}/{len(todo)}\n")
        for number, p in item.passages:
            print(f"[S{number}] page {p.pdf_page} : {' '.join(p.text.split())}\n")
        print(f"QUESTION : {item.question}\nPHRASE   : {item.sentence}\n")
        reply = ""
        while reply not in ("o", "n", "q"):
            reply = ask("Soutenue, et pour ce type de patient ? (o/n, q = pause) ").strip().lower()
        if reply == "q":
            return "Pause : relancer la même commande pour continuer."
        notes[item.key] = reply == "o"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(notes, indent=2), encoding="utf-8")
    r = compare(split[OLD], split[NEW], notes)
    if r is None:
        return "Aucune question à laquelle les deux prompts ont répondu."
    lo, hi = r["IC95"]
    verdict = "différence nette sur ces questions" if r["conclusive"] else "non concluant"
    return (
        f"Phrases non soutenues (n={r['n']} questions) : {OLD} {r['old']:.2f}, "
        f"{NEW} {r['new']:.2f}\n{NEW} - {OLD} : IC95 [{lo:.2f} ; {hi:.2f}], {verdict}."
    )


def find_pdf(given: str | None) -> Path:
    if given:
        return Path(given)
    candidates = sorted(p for p in (ROOT / "data" / "raw").glob("*.pdf") if "acs" in p.name.lower())
    if not candidates:
        sys.exit("PDF ACS introuvable dans data/raw/. Utiliser --pdf CHEMIN_DU_PDF")
    return candidates[0]


def main(argv: list[str] | None = None, llm=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdf")
    parser.add_argument("--questions", default=ROOT / "data" / "evaluation" / "questions.jsonl")
    parser.add_argument("--recherche-seule", action="store_true")
    parser.add_argument("--fidelite", action="store_true", help="noter les phrases à l'aveugle")
    parser.add_argument("--jeu", choices=("dev", "test"), default="dev")
    parser.add_argument("--pause", type=float, default=15.0, help="secondes après un appel")
    args = parser.parse_args(argv)

    questions = [q for q in load_questions(args.questions) if q.get("split", "dev") == args.jeu]
    pdf = find_pdf(args.pdf)
    # 2000 : le raisonnement du modèle compte dans la limite de tokens.
    model = llm or GroqLLM(max_tokens=2000)
    paced = Paced(model, args.pause)
    retriever = TranslatedBM25(load_chunks(pdf), lambda q: paced(TRADUCTION, q))
    print(f"{pdf.name} : {len(retriever.chunks)} passages, {len(questions)} questions")

    result = evaluate_retriever(retriever, questions)
    s = result["summary"]
    print(f"Recherche provisoire : recall@5 = {s['recall@5']:.2f}, MRR = {s['MRR']:.2f}")
    for row in result["per_question"]:
        print(f"  {row['id']} : première bonne page au rang {row['rank'] or '> 20'}")
    if args.recherche_seule:
        return

    answers: dict[str, list[Answer]] = {v: [] for v in (OLD, NEW)}
    for n, q in enumerate(questions, 1):
        for version in (OLD, NEW):
            prompt = PROMPTS[version]
            a = answer(q["question"], retriever, llm=lambda _, user, p=prompt: paced(p, user), k=K)
            if not a.text:
                sys.exit(f"Réponse vide pour {q['id']} ({version}) : montrer ce message.")
            answers[version].append(a)
        print(f"  {n}/{len(questions)} {q['id']} fait", flush=True)

    if args.fidelite:
        print("\n" + review(questions, answers, RESULTS / "fidelite.json"))
        return

    table = summary(questions, answers)
    out = RESULTS / "compare_prompts.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    name = getattr(model, "model", "?")
    head = f"# Prompt {OLD} / {NEW}, modèle {name}, LOCAL, NE PAS PUBLIER\n\n"
    out.write_text(head + table + "\n" + details(questions, answers) + "\n", encoding="utf-8")
    print(f"\n{table}\n\nRéponses : {out}")
    print("Avant de lire ce fichier, noter les phrases à l'aveugle avec --fidelite.")


if __name__ == "__main__":
    main()
