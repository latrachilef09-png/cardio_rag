"""Schéma d'un passage renvoyé par n'importe quel retriever.

Changer un champ = incrémenter SCHEMA_VERSION et réexporter le JSON Schema
(python -m cardio_rag.rag_contract.export_schema).

doc_id      = `document_id` du manifest (data/corpus_manifest.csv), ex. acs_2023.
doc_version = 12 premiers caractères de content_sha256 (texte extrait, tampons retirés), jamais
              le sha256 du PDF : l'ESC tamponne chaque téléchargement, le contenu ne change pas.
              L'édition officielle (ex. "2023") reste dans le manifest : official_version.
"""

from __future__ import annotations

import hashlib
import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.0.0"


def make_doc_version(content_sha256: str) -> str:
    """content_sha256 (64 hexa) -> version interne du contenu (12 premiers caractères)."""
    value = content_sha256.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("content_sha256 doit contenir 64 caractères hexadécimaux")
    return value[:12]


def make_chunk_id(doc_id: str, doc_version: str, pdf_page: int, char_start: int) -> str:
    """sha256(doc_id|doc_version|pdf_page|char_start)[:16].

    Même contenu + même position = même id (fin des uuid4 de la v0, cause du doublon de 573
    chunks). Contenu du document modifié = nouveau doc_version = nouveaux ids.

    Attention : la longueur du passage n'entre pas dans l'id. Deux découpages (800 et 1200
    caractères) qui commencent au même endroit donnent le MÊME id pour des textes différents.
    Il faut donc un index (et un cache d'embeddings) séparé par configuration de découpage.
    """
    key = f"{doc_id}|{doc_version}|{pdf_page}|{char_start}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


class Passage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    chunk_id: str = Field(
        pattern=r"^[0-9a-f]{16}$",
        description="make_chunk_id(doc_id, doc_version, pdf_page, char_start)",
    )
    doc_id: str = Field(min_length=1, description="document_id du manifest, ex. acs_2023")
    doc_version: str = Field(
        pattern=r"^[0-9a-f]{12}$",
        description="make_doc_version(content_sha256) : version interne, PAS l'édition officielle",
    )
    pdf_page: int = Field(
        ge=1,
        description="Page PDF 1-based où COMMENCE le passage. C'est elle qui est citée et évaluée.",
    )
    printed_page: Optional[str] = Field(
        default=None,
        description="Numéro imprimé, pour l'affichage seulement (ex. '3721'). None si inconnu.",
    )
    char_start: int = Field(
        ge=0, description="Décalage en caractères du début du passage dans le texte de pdf_page"
    )
    section: Optional[str] = Field(
        default=None, description="Titre de section le plus proche, si détecté"
    )
    text: str = Field(min_length=1, description="Texte du passage, tel qu'envoyé au LLM")
    score: float = Field(
        description="Plus haut = plus pertinent. Comparable seulement au sein d'une même réponse."
    )
    rank: int = Field(ge=1, description="Position 1-based dans la liste renvoyée")

    @model_validator(mode="after")
    def _chunk_id_matches(self) -> "Passage":
        expected = make_chunk_id(self.doc_id, self.doc_version, self.pdf_page, self.char_start)
        if self.chunk_id != expected:
            raise ValueError(f"chunk_id {self.chunk_id} != make_chunk_id(...) = {expected}")
        return self
