"""Pose une question au pipeline : retriever -> prompt -> Groq -> réponse citée ou refus.

Tant que l'index réel n'est pas branché, on utilise FakeRetriever (passages FICTIFS).

    python scripts/ask.py "Peut-on raccourcir la DAPT chez les patients après un SCA ?"
    python scripts/ask.py "Comment traiter une crise de migraine chez les patients ?"
    python scripts/ask.py "Combien de temps dure la double antiagrégation après un SCA ?"
"""

from __future__ import annotations

import sys

from cardio_rag.generation.answer import answer
from cardio_rag.generation.llm import GroqLLM
from cardio_rag.rag_contract import FIXTURES, FakeRetriever


def main(question: str) -> None:
    llm = GroqLLM()
    ans = answer(question, FakeRetriever(FIXTURES), llm=llm, k=5)
    print("PASSAGES :")
    for i, p in enumerate(ans.sources, 1):
        print(f"  [S{i}] {p.doc_id} p.{p.pdf_page}  score={p.score}  {p.text[:70]}...")
    if ans.notice:
        print(f"\n⚠ {ans.notice}")
    print(f"\nRÉPONSE ({llm.model}, appels API : {llm.calls}) :\n{ans.text}")
    print(f"\nCITÉ : {ans.cited()}   REFUS : {ans.refused}")


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "Peut-on raccourcir la DAPT chez les patients après un SCA ?")
