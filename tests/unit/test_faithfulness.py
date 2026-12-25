"""Fidélité : découpage en phrases, notation à l'aveugle, comparaison appariée."""

import pytest

from cardio_rag.evaluation.faithfulness import compare, items, split_sentences, to_review
from cardio_rag.generation.answer import REFUSAL, Answer
from cardio_rag.rag_contract import FIXTURES, FakeRetriever

A = "Il faut mesurer ce marqueur une fois [S1]."
B = "Il faut répéter cette mesure chaque année [S2]."


@pytest.fixture
def ps():
    return FakeRetriever(FIXTURES).retrieve("fictif", 3)


def test_phrases_et_citation_apres_le_point():
    text = "Première phrase assez longue. [S1] Deuxième phrase assez longue [S2]."
    assert split_sentences(text) == [
        "Première phrase assez longue [S1] .",
        "Deuxième phrase assez longue [S2].",
    ]


def test_un_refus_ne_donne_aucune_phrase(ps):
    assert items("q", Answer(REFUSAL, ps)) == []


def test_phrase_identique_notee_une_seule_fois(ps):
    old, new = items("q", Answer(f"{A} {B}", ps)), items("q", Answer(A, ps))
    todo = to_review(old + new, {})
    assert len(todo) == 2
    assert to_review(old + new, {todo[0].key: True}) == [todo[1]]


def test_la_note_depend_des_passages(ps):
    first = items("q", Answer(A, ps))[0]
    other = items("q", Answer(A, ps[1:]))[0]
    assert first.key != other.key


def test_source_inventee_non_soutenue(ps):
    old = items("q", Answer("Cette phrase cite une source inventée [S9].", ps))
    new = items("q", Answer(A, ps))
    assert to_review(old, {}) == []
    r = compare([old], [new], {new[0].key: True})
    assert (r["old"], r["new"]) == (1.0, 0.0)


def test_comparaison_appariee_sans_les_refus(ps):
    good, bad = items("q", Answer(A, ps)), items("q", Answer(f"{A} {B}", ps))
    notes = {good[0].key: True, bad[1].key: False}
    r = compare([bad, good, good], [good, good, []], notes)
    assert r["n"] == 2 and r["old"] == 0.25 and r["new"] == 0.0
    assert not r["conclusive"]  # une seule question améliorée ne suffit pas
    assert compare([[]], [good], notes) is None
