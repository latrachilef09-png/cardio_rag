"""Contrat Passage v1.0.0 : identifiants, règles de liste, schéma JSON, fixtures."""

import hashlib
import json

import pytest

from cardio_rag.rag_contract import (
    FIXTURES,
    FakeRetriever,
    Passage,
    check_results,
    make_chunk_id,
    make_doc_version,
)
from cardio_rag.rag_contract.export_schema import OUT, render
from cardio_rag.utils.text import strip_download_stamp


@pytest.fixture
def fake():
    return FakeRetriever(FIXTURES)


def test_fake_retriever_respecte_le_contrat(fake):
    out = fake.retrieve("aspirin dual antiplatelet", 5)
    check_results(out, 5)
    assert out and out[0].rank == 1


def test_liste_vide_autorisee(fake):
    assert fake.retrieve("zzzz qwxy", 5) == []
    check_results([], 5)


def test_chunk_id_falsifie_refuse(fake):
    p = fake.retrieve("aspirin", 1)[0]
    with pytest.raises(ValueError):
        Passage(**(p.model_dump() | {"pdf_page": 99}))


def test_chunk_id_formule_du_contrat():
    attendu = hashlib.sha256(b"acs_2023|0123456789ab|26|0").hexdigest()[:16]
    assert make_chunk_id("acs_2023", "0123456789ab", 26, 0) == attendu
    assert make_chunk_id("acs_2023", "ba9876543210", 26, 0) != attendu


def test_doc_version_vient_du_contenu(fake):
    assert make_doc_version("AB" * 32) == "abababababab"
    with pytest.raises(ValueError):
        make_doc_version("2023")
    p = fake.retrieve("aspirin", 1)[0]
    edition = {"doc_version": "2023", "chunk_id": make_chunk_id(p.doc_id, "2023", p.pdf_page, 0)}
    with pytest.raises(ValueError, match="doc_version"):
        Passage(**(p.model_dump() | edition))


def test_tampon_esc_ne_change_pas_le_chunk_id():
    corps = "Recommendations for oxygen\nClass I Level C\n"
    stamp = "Downloaded from academic.oup.com/eurheartj/article/44/38/3720/7243210 by guest on {}\n"
    dl_18 = corps + stamp.format("18 December 2026")
    dl_19 = corps + stamp.format("19 December 2026")
    assert dl_18 != dl_19
    ids = set()
    for texte in (dl_18, dl_19):
        contenu = hashlib.sha256(strip_download_stamp(texte).encode("utf-8")).hexdigest()
        ids.add(make_chunk_id("acs_2023", make_doc_version(contenu), 26, 0))
    assert len(ids) == 1


def test_fixtures_sont_fictives():
    for d in json.loads(FIXTURES.read_text("utf-8")):
        assert d["text"].startswith("[FICTIF")


def test_schema_json_synchronise():
    assert OUT.read_text("utf-8") == render(), (
        "relancer : python -m cardio_rag.rag_contract.export_schema"
    )
