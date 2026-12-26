"""Garde-fous de la génération : métriques, refus, citations."""

import pytest

from cardio_rag.evaluation.answer_metrics import answer_report, citation_accuracy, clopper_pearson
from cardio_rag.evaluation.retrieval_metrics import bootstrap_ci, mean_metrics, paired_diff
from cardio_rag.generation.answer import REFUSAL, Answer, answer, normalize_citations
from cardio_rag.rag_contract import FIXTURES, FakeRetriever


@pytest.fixture
def fake():
    return FakeRetriever(FIXTURES)


def test_metriques_calcul_a_la_main():
    m = mean_metrics([1, 4, None, 2])  # MRR = (1 + 1/4 + 0 + 1/2) / 4
    assert m["MRR"] == pytest.approx(0.4375)
    assert m["recall@3"] == 0.5 and m["recall@5"] == 0.75


def test_bootstrap_deterministe():
    v = [1.0, 0.0, 1.0, 1.0, 0.0]
    assert bootstrap_ci(v, seed=1) == bootstrap_ci(v, seed=1)


def test_diff_appariee_nulle_quand_identique():
    d = paired_diff([1, 3, None], [1, 3, None])
    assert d["diff"] == 0 and not d["conclusive"]


def test_refus_sans_passage(fake):
    a = answer("zzzz qwxy", fake, llm=lambda s, u: "ne doit pas être appelé")
    assert a.refused and a.text == REFUSAL


def test_citations_resolues(fake):
    ps = fake.retrieve("fictif", 3)
    a = Answer("Réponse [S1] et [S2]. [S9] n'existe pas.", ps)
    assert a.cited() == [(ps[0].doc_id, ps[0].pdf_page), (ps[1].doc_id, ps[1].pdf_page)]
    assert citation_accuracy(a, {(ps[0].doc_id, ps[0].pdf_page)}) == 0.5


def test_refus_toujours_lu_avec_faux_refus(fake):
    ps = fake.retrieve("fictif", 3)
    gold = [{"doc_id": ps[0].doc_id, "pdf_page": ps[0].pdf_page}]
    pairs = [
        ({"id": "in", "gold": gold}, Answer(REFUSAL, ps)),
        ({"id": "out", "gold": []}, Answer(REFUSAL, [])),
    ]
    r = answer_report(pairs)
    assert r["correct_refusal"]["mean"] == 1.0
    assert r["false_refusal"]["mean"] == 1.0  # « tout refuser » est démasqué


def test_ecg_hors_perimetre(fake):
    with pytest.raises(NotImplementedError):
        answer("q", fake, patient_context={"ecg": "..."})


def test_citations_autres_formats(fake):
    ps = fake.retrieve("fictif", 3)
    for texte in ("Oui【S2】.", "Oui [ S2 ].", "Oui [**S2**].", "Oui [S2]."):
        assert Answer(texte, ps).cited() == [(ps[1].doc_id, ps[1].pdf_page)], texte
    assert normalize_citations("[S1, S2] [S1 et S3] 【S4】") == "[S1][S2] [S1][S3] [S4]"
    assert normalize_citations("ST [voir S1] et [12]") == "ST [voir S1] et [12]"


@pytest.mark.parametrize(
    "successes, n, attendu",
    [(8, 8, (0.6306, 1.0)), (0, 11, (0.0, 0.2849)), (5, 10, (0.1871, 0.8129))],
)
def test_clopper_pearson_valeurs_connues(successes, n, attendu):
    assert clopper_pearson(successes, n) == pytest.approx(attendu, abs=1e-4)


def test_clopper_pearson_entrees_invalides():
    for successes, n in ((0, 0), (3, 2), (-1, 5)):
        with pytest.raises(ValueError):
            clopper_pearson(successes, n)


def test_ic_des_refus_non_degenere(fake):
    ps = fake.retrieve("fictif", 3)
    gold = [{"doc_id": ps[0].doc_id, "pdf_page": ps[0].pdf_page}]
    pairs = [({"id": f"out{i}", "gold": []}, Answer(REFUSAL, [])) for i in range(8)]
    pairs += [({"id": f"in{i}", "gold": gold}, Answer("Oui [S1].", ps)) for i in range(11)]
    r = answer_report(pairs)
    assert r["correct_refusal"]["mean"] == 1.0 and r["false_refusal"]["mean"] == 0.0
    assert r["correct_refusal"]["IC95"] == pytest.approx((0.6306, 1.0), abs=1e-4)
    assert r["false_refusal"]["IC95"] == pytest.approx((0.0, 0.2849), abs=1e-4)


def test_citation_avec_caractere_invisible(fake):
    ps = fake.retrieve("fictif", 3)
    assert normalize_citations("Oui [\u200bS3] [\u200bS1]") == "Oui [S3] [S1]"
    assert Answer("Oui [\u200bS2].", ps).cited() == [(ps[1].doc_id, ps[1].pdf_page)]
