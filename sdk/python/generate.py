"""Writes ``_operations.py`` from the wire contract that ``potpie schema`` prints.

    potpie schema | python sdk/python/generate.py

With ``--check`` it writes nothing, and fails if the file is not up to date.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

TARGET = Path(__file__).parent / "src" / "potpie_sdk" / "_operations.py"
# What a caller nearly always gives, so these need no name.
POSITIONAL = {
    "resolve": ["task"],
    "search": ["query"],
    "record": ["record_type", "summary"],
}
SCALARS = {
    "string": "str",
    "datetime": "str",
    "integer": "int",
    "number": "float",
    "boolean": "bool",
    "null": "None",
    "any": "Any",
}
HEADER = '''\
"""The operations and types of protocol {protocol}.

``sdk/python/generate.py`` writes this file from ``potpie schema``. Do not edit it.
"""

# ruff: noqa: E501
# fmt: off

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, TypedDict

from potpie_sdk._outcome import Outcome

# These change nothing, so a caller can safely repeat them (PRO-14).
READS = frozenset(
    {reads}
)
'''
CLASS = '''

def _given(fields: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in fields.items() if value is not None}


class Operations:
    """One method for each operation.

    A field that is ``None`` is not sent, so the host uses its default. An older
    host may lack an operation, and then refuses it by name.
    """

    def call(
        self,
        operation: str,
        payload: Mapping[str, Any] | None = None,
        *,
        confirm: bool = False,
    ) -> Outcome[Any]:
        raise NotImplementedError
'''


def python_type(schema: dict[str, Any]) -> str:
    kind = schema["kind"]
    if kind in SCALARS:
        return SCALARS[kind]
    if kind == "ref":
        return str(schema["name"])
    if kind in ("literal", "enum"):
        return f"Literal[{', '.join(json.dumps(one) for one in schema['values'])}]"
    if kind == "array":
        return f"list[{python_type(schema['items'])}]"
    if kind == "map":
        return f"dict[{python_type(schema['keys'])}, {python_type(schema['values'])}]"
    if kind == "union":
        return " | ".join(python_type(one) for one in schema["options"])
    raise ValueError(f"no Python type for {kind!r}")


def typed_dict(name: str, fields: list[dict[str, Any]]) -> str:
    """A field with a default can be missing in the answer of an older host."""

    def body(chosen: list[dict[str, Any]]) -> str:
        return "".join(
            f"    {one['name']}: {python_type(one['schema'])}\n" for one in chosen
        )

    required = [one for one in fields if one.get("required")]
    optional = [one for one in fields if not one.get("required")]
    if not required:
        return f"\n\nclass {name}(TypedDict, total=False):\n{body(optional) or '    pass' + chr(10)}"
    if not optional:
        return f"\n\nclass {name}(TypedDict):\n{body(required)}"
    # `NotRequired` needs Python 3.11.
    return (
        f"\n\nclass _{name}(TypedDict):\n{body(required)}"
        f"\n\nclass {name}(_{name}, total=False):\n{body(optional)}"
    )


def method(name: str, operation: dict[str, Any], types: dict[str, Any]) -> str:
    fields = {
        one["name"]: python_type(one["schema"])
        for one in types[operation["request"]["name"]]["fields"]
    }
    first = list(POSITIONAL.get(name, []))
    first += [
        one["name"]
        for one in types[operation["request"]["name"]]["fields"]
        if one.get("required") and one["name"] not in first
    ]
    named = [one for one in fields if one not in first]
    lines = ["self", *(f"{one}: {fields[one]}" for one in first)]
    if named or operation["destructive"]:
        lines.append("*")
    for one in named:
        lines.append(f"{one}: {fields[one].removesuffix(' | None')} | None = None")
    if operation["destructive"]:
        lines.append("confirm: bool = False")
    arguments = "".join(f"        {line},\n" for line in lines)
    sent = "".join(f'            "{one}": {one},\n' for one in [*first, *named])
    payload = f"{{\n{sent}        }}" if sent else "{}"
    confirm = ", confirm=confirm" if operation["destructive"] else ""
    doc = f"Runs ``{name}``."
    if operation["destructive"]:
        doc += " It deletes or replaces data, so it needs ``confirm=True``."
    return (
        f"\n    def {name.replace('.', '_')}(\n{arguments}    )"
        f" -> Outcome[{python_type(operation['result'])}]:\n"
        f'        """{doc}"""\n'
        f'        return self.call("{name}", _given({payload}){confirm})\n'
    )


def generate(schema: dict[str, Any]) -> str:
    types, operations = schema["types"], schema["operations"]
    requests = {one["request"]["name"] for one in operations.values()}
    reads = sorted(
        name
        for name, one in operations.items()
        if one["safety"] == "shared_context_read"
    )
    text = HEADER.format(
        protocol=schema["protocol_version"],
        reads="{\n" + "".join(f'        "{one}",\n' for one in reads) + "    }",
    )
    for name, one in sorted(types.items()):
        # The fields of a request are the parameters of its method.
        if name not in requests:
            text += typed_dict(name, one["fields"])
    text += CLASS
    for name, one in sorted(operations.items()):
        text += method(name, one, types)
    return text


def main() -> int:
    text = generate(json.load(sys.stdin))
    if "--check" not in sys.argv[1:]:
        TARGET.write_text(text, encoding="utf-8")
        return 0
    if TARGET.read_text(encoding="utf-8") == text:
        return 0
    sys.stderr.write(
        f"{TARGET.name} is not up to date. Run: "
        "cargo run -p potpie-cli -- schema | python sdk/python/generate.py\n"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
