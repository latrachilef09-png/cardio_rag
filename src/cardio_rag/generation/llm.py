"""Client LLM (Groq) avec cache disque : même prompt = même réponse, sans rappeler l'API.

Pourquoi un cache ? Une évaluation relance les mêmes 48 questions des dizaines de fois.
Sans cache : quota Groq brûlé, erreurs 429, et des réponses qui peuvent varier d'un run à l'autre.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

DEFAULT_MODEL = "openai/gpt-oss-120b"
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Lit KEY=VALUE depuis .env sans écraser l'environnement. Pas de dépendance en plus."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class GroqLLM:
    """Appelable comme ``llm(system, user) -> str``, la signature attendue par ``answer()``."""

    def __init__(
        self,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1000,
        cache_dir: str | Path = PROJECT_ROOT / "cache" / "llm",
        client=None,
    ):
        load_dotenv()
        self.model = model or os.environ.get("LLM_MODEL") or DEFAULT_MODEL
        self.temperature, self.max_tokens = temperature, max_tokens
        self.cache_dir = Path(cache_dir)
        self.calls = 0  # appels réels à l'API (hors cache)
        if client is None:
            from groq import Groq

            if not os.environ.get("GROQ_API_KEY"):
                raise RuntimeError("GROQ_API_KEY absente : la mettre dans .env (jamais dans Git)")
            client = Groq(max_retries=5)  # le SDK réessaie seul sur 429 et 5xx
        self.client = client

    def _key(self, system: str, user: str) -> str:
        blob = json.dumps([self.model, self.temperature, self.max_tokens, system, user])
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def __call__(self, system: str, user: str) -> str:
        path = self.cache_dir / f"{self._key(system, user)}.json"
        if path.exists():
            return json.loads(path.read_text("utf-8"))["text"]
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        self.calls += 1
        text = (resp.choices[0].message.content or "").strip()
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"model": self.model, "system": system, "user": user, "text": text}
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), "utf-8")
        return text
