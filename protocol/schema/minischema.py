"""Stdlib-only JSON Schema (2020-12 subset) validator for protocol/schema/v1.json.

Supports exactly the keywords the schema uses: $ref (local '#/...'), type, enum, const,
pattern, minLength, maxLength, minimum, maximum, minItems, maxItems, items, uniqueItems, required,
properties, additionalProperties, anyOf, oneOf, allOf, if/then. Anything else raises,
so a schema edit that needs a new keyword fails loudly instead of being ignored.

The schema is lenient (unknown properties allowed, forward-compatible; only 'error' is
closed). strict=True closes every object that has 'type: object' + 'properties' and no
'additionalProperties' -- the opt-in used by tests, the mock self-check and gen_vectors.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parent / "v1.json"

KNOWN = {
    "$schema", "$id", "$ref", "$defs", "$comment", "title", "description",
    "type", "enum", "const", "pattern", "minLength", "maxLength", "minimum", "maximum",
    "minItems", "maxItems", "items", "uniqueItems", "required", "properties",
    "additionalProperties", "anyOf", "oneOf", "allOf", "if", "then",
}

_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def _eq(a, b) -> bool:
    # JSON equality: True != 1
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


def close_objects(node):
    """Copy of a schema with every open 'type: object' + 'properties' node closed (strict mode)."""
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k in ("const", "enum"):
                out[k] = v
            elif k in ("properties", "$defs"):
                out[k] = {name: close_objects(sub) for name, sub in v.items()}
            else:
                out[k] = close_objects(v)
        if out.get("type") == "object" and "properties" in out and "additionalProperties" not in out:
            out["additionalProperties"] = False
        return out
    if isinstance(node, list):
        return [close_objects(x) for x in node]
    return node


class Validator:
    def __init__(self, root: dict, strict: bool = False):
        self.strict = strict
        self.root = close_objects(root) if strict else root
        self._check_keywords(self.root)

    @classmethod
    def load(cls, path: Path = SCHEMA_PATH, strict: bool = False) -> "Validator":
        return cls(json.loads(path.read_text(encoding="utf-8")), strict=strict)

    def _check_keywords(self, node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k in ("properties", "$defs"):
                    for sub in v.values():
                        self._check_keywords(sub)
                    continue
                if k not in KNOWN:
                    raise ValueError(f"minischema: unsupported keyword {k!r}")
                if k in ("const", "enum"):
                    continue
                self._check_keywords(v)
        elif isinstance(node, list):
            for x in node:
                self._check_keywords(x)

    def resolve(self, ref: str) -> dict:
        if not ref.startswith("#/"):
            raise ValueError(f"only local refs supported: {ref}")
        node = self.root
        for part in ref[2:].split("/"):
            node = node[part]
        return node

    def errors(self, value, schema: dict | str, path: str = "$") -> list[str]:
        if isinstance(schema, str):
            schema = self.resolve(schema if schema.startswith("#") else f"#/$defs/{schema}")
        if schema is True:
            return []
        if schema is False:
            return [f"{path}: not allowed"]
        out: list[str] = []
        if "$ref" in schema:
            out += self.errors(value, self.resolve(schema["$ref"]), path)
        if "type" in schema:
            types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
            if not any(_TYPES[t](value) for t in types):
                return out + [f"{path}: expected {schema['type']}, got {type(value).__name__}"]
        if "const" in schema and not _eq(value, schema["const"]):
            out.append(f"{path}: expected const {schema['const']!r}, got {value!r}")
        if "enum" in schema and not any(_eq(value, e) for e in schema["enum"]):
            out.append(f"{path}: {value!r} not in {schema['enum']}")
        if isinstance(value, str):
            if "pattern" in schema and not re.search(schema["pattern"], value):
                out.append(f"{path}: {value!r} !~ /{schema['pattern']}/")
            if "minLength" in schema and len(value) < schema["minLength"]:
                out.append(f"{path}: shorter than {schema['minLength']}")
            if "maxLength" in schema and len(value) > schema["maxLength"]:
                out.append(f"{path}: longer than {schema['maxLength']}")
        if _TYPES["number"](value):
            if "minimum" in schema and value < schema["minimum"]:
                out.append(f"{path}: {value} < {schema['minimum']}")
            if "maximum" in schema and value > schema["maximum"]:
                out.append(f"{path}: {value} > {schema['maximum']}")
        if isinstance(value, list):
            if "minItems" in schema and len(value) < schema["minItems"]:
                out.append(f"{path}: fewer than {schema['minItems']} items")
            if "maxItems" in schema and len(value) > schema["maxItems"]:
                out.append(f"{path}: more than {schema['maxItems']} items")
            if schema.get("uniqueItems"):
                seen = [json.dumps(v, sort_keys=True) for v in value]
                if len(seen) != len(set(seen)):
                    out.append(f"{path}: items not unique")
            if "items" in schema:
                for i, v in enumerate(value):
                    out += self.errors(v, schema["items"], f"{path}[{i}]")
        if isinstance(value, dict):
            for r in schema.get("required", []):
                if r not in value:
                    out.append(f"{path}: missing required {r!r}")
            props = schema.get("properties", {})
            for k, v in value.items():
                if k in props:
                    out += self.errors(v, props[k], f"{path}.{k}")
                elif "additionalProperties" in schema:
                    ap = schema["additionalProperties"]
                    if ap is False:
                        out.append(f"{path}: unexpected property {k!r}")
                    elif isinstance(ap, dict):
                        out += self.errors(v, ap, f"{path}.{k}")
        if "allOf" in schema:
            for s in schema["allOf"]:
                out += self.errors(value, s, path)
        if "anyOf" in schema:
            branches = [self.errors(value, s, path) for s in schema["anyOf"]]
            if all(branches):
                out.append(f"{path}: matches no anyOf branch ({'; '.join(b[0] for b in branches)})")
        if "oneOf" in schema:
            branches = [self.errors(value, s, path) for s in schema["oneOf"]]
            ok = sum(1 for b in branches if not b)
            if ok != 1:
                detail = "; ".join(b[0] for b in branches if b)
                out.append(f"{path}: matches {ok} oneOf branches, need 1 ({detail})")
        if "if" in schema and not self.errors(value, schema["if"], path) and "then" in schema:
            out += self.errors(value, schema["then"], path)
        return out