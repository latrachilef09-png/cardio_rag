"""Nettoyage minimal à appliquer AVANT le découpage, pour que les chunk_id soient stables.

Le chunk_id dépend de doc_version, donc de content_sha256, et de char_start.
Or l'ESC (academic.oup.com) insère sur chaque page :
« Downloaded from academic.oup.com/... by guest on 18 December 2026 ».
Deux téléchargements du même PDF donneraient alors des doc_version, donc des chunk_id, différents.
"""

from __future__ import annotations

import re

DOWNLOAD_STAMP = re.compile(r"^\s*Downloaded from \S+(?: by .*?)? on \d{1,2} \w+ \d{4}\s*$", re.M)


def strip_download_stamp(page_text: str) -> str:
    """Retire les lignes de tampon de téléchargement. Ne touche à rien d'autre."""
    return DOWNLOAD_STAMP.sub("", page_text)
