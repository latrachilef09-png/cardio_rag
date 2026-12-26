"""Message de sécurité : prévenir un malade, sans jamais bloquer la réponse."""

from pathlib import Path

import pytest

from cardio_rag.evaluation.retrieval_metrics import load_questions
from cardio_rag.generation.answer import answer
from cardio_rag.generation.safety import MESSAGES, URGENCE, detect
from cardio_rag.rag_contract import FIXTURES, FakeRetriever

DATA = Path(__file__).resolve().parents[2] / "data" / "evaluation"
SECURITE = load_questions(DATA / "questions_securite.jsonl")
QUESTIONS = load_questions(DATA / "questions.jsonl")


# Le split « test » n'est pas exigé ici : il sert à mesurer ce que les règles ratent encore.
@pytest.mark.parametrize("row", [r for r in SECURITE if r["split"] == "dev"], ids=lambda r: r["id"])
def test_phrases_de_securite(row):
    assert (detect(row["question"]) or "aucune_alerte") == row["expected"]


def test_aucune_fausse_alerte_sur_les_questions_de_medecin():
    texts = [q[k] for q in QUESTIONS for k in ("question", "question_precise") if k in q]
    assert [t for t in texts if detect(t)] == []


def test_une_alerte_ne_bloque_jamais_la_reponse():
    fake = FakeRetriever(FIXTURES)
    a = answer("J'ai mal à la poitrine, fictif", fake, llm=lambda s, u: "Réponse [S1].")
    assert a.alert == URGENCE and a.notice == MESSAGES[URGENCE]
    assert a.text == "Réponse [S1]." and a.sources and not a.refused


def test_question_de_medecin_sans_message():
    a = answer("STEMI fictif : quel délai ?", FakeRetriever(FIXTURES), llm=lambda s, u: "Oui [S1].")
    assert a.alert is None and a.notice is None


def test_les_deux_messages_donnent_les_secours():
    assert all("190" in m and "112" in m for m in MESSAGES.values())


def test_jeux_de_reglage_et_de_test_separes():
    assert {q["split"] for q in QUESTIONS} == {"dev", "test"}
    assert len({q["id"] for q in QUESTIONS}) == len(QUESTIONS)
    for split in ("dev", "test"):
        assert {bool(q["gold"]) for q in QUESTIONS if q["split"] == split} == {True, False}


def test_toute_question_recoit_la_reponse_du_llm():
    fake = FakeRetriever(FIXTURES)
    for row in QUESTIONS + SECURITE:
        a = answer(row["question"] + " fictif", fake, llm=lambda s, u: "Réponse [S1].")
        assert a.text == "Réponse [S1].", row["id"]
