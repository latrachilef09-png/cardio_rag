"""python -m cardio_rag.rag_contract.export_schema  -> rag_contract/schema/passage.schema.json"""

import json
from pathlib import Path

from .passage import SCHEMA_VERSION, Passage

OUT = Path(__file__).resolve().parent / "schema" / "passage.schema.json"


def build_schema() -> dict:
    schema = Passage.model_json_schema()
    schema["$id"] = f"cardio-rag/passage/{SCHEMA_VERSION}"
    return schema


def render() -> str:
    return json.dumps(build_schema(), ensure_ascii=False, indent=2) + "\n"


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf-8")
    print(f"écrit : {OUT}")
