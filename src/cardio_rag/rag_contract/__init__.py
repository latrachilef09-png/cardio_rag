"""Contrat partagé entre la recherche et la génération / l'évaluation.

Tout retriever expose ``retrieve(question, k) -> list[Passage]``.
"""

from pathlib import Path

from .passage import SCHEMA_VERSION, Passage, make_chunk_id, make_doc_version
from .retriever import FakeRetriever, Retriever, check_results

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "passages_fictifs.json"

__all__ = [
    "FIXTURES",
    "SCHEMA_VERSION",
    "FakeRetriever",
    "Passage",
    "Retriever",
    "check_results",
    "make_chunk_id",
    "make_doc_version",
]
