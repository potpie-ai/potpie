"""Write reproducible Python answers for the Rust record and redaction tests."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from potpie_context_engine.core.resource_projection import project_resource_text

from .test_record_reference import CASES, answer


def generate(seed: int, output: Path) -> None:
    rng = random.Random(seed)
    templates = [
        case["given"] for case in json.loads(CASES.read_text(encoding="utf-8"))
    ]
    records = []
    alphabet = 'Ax-: é中α👋0_\\"\t\n'
    for i in range(1000):
        template = rng.choice(templates)
        text = "".join(rng.choices(alphabet, k=rng.choice([1, 16, 48, 121, 512])))
        given = {
            **template,
            "summary": template["summary"] + text,
            "scope": rng.choice(templates)["scope"],
            "source_refs": rng.choice([[], [text], ["gh:pr:7", text, text]]),
            "idempotency_key": rng.choice([None, " ", f" key-{i} "]),
        }
        records.append({"name": f"{seed}:{i}", "given": given, "answer": answer(given)})

    texts = []
    for _ in range(60_000):
        key = rng.choice(
            ["token", "privateKey", "API-key", "db_password", "tokens", "note"]
        )
        key = rng.choice(["", "client_", "α" * 115, "x" * 121]) + key
        value = "".join(rng.choices(alphabet, k=rng.randrange(40)))
        field = json.dumps({key: value, "keep": 7}, ensure_ascii=False)
        text = rng.choice(
            [field, f"[{field}]", "log: " + field, field[1:-1], field[:-3]]
        )
        texts.append([text, project_resource_text(text)])

    output.write_text(
        json.dumps([records, texts], ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    generate(int(sys.argv[1]), Path(sys.argv[2]))
