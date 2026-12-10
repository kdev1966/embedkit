"""A small JSON Schema subset, to check structured model outputs (EK-8) without pydantic.

Supported: ``type`` (object, array, string, number, integer, boolean, null, or a list of
them), ``properties``, ``required``, ``additionalProperties: false``, ``items``, ``enum``,
``minimum`` / ``maximum``, ``minItems`` / ``maxItems``, ``maxLength``. The same schema is
given to llama.cpp to constrain generation; this check guards against what slips through.
"""

from __future__ import annotations

from . import EmbedkitError


class SchemaError(EmbedkitError):
    """Data that does not match its schema; the message is in French."""


_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "null": type(None),
}


def _is(value: object, name: str) -> bool:
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if name not in _TYPES:
        raise SchemaError(f"type de schéma non pris en charge : {name}")
    return isinstance(value, _TYPES[name])


def validate(value: object, schema: dict, where: str = "réponse") -> None:
    """Raise SchemaError when ``value`` does not match ``schema``."""
    kind = schema.get("type")
    if kind is not None:
        kinds = kind if isinstance(kind, list) else [kind]
        if not any(_is(value, k) for k in kinds):
            raise SchemaError(f"{where} : type attendu {' ou '.join(kinds)}")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaError(f"{where} : valeur « {value} » hors de la liste permise")
    if isinstance(value, int | float) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaError(f"{where} : inférieur à {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaError(f"{where} : supérieur à {schema['maximum']}")
    if isinstance(value, str) and len(value) > schema.get("maxLength", len(value)):
        raise SchemaError(f"{where} : texte trop long")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            raise SchemaError(f"{where} : trop peu d'éléments")
        if len(value) > schema.get("maxItems", len(value)):
            raise SchemaError(f"{where} : trop d'éléments")
        if "items" in schema:
            for i, item in enumerate(value):
                validate(item, schema["items"], f"{where}[{i}]")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                raise SchemaError(f"{where} : champ « {key} » manquant")
        if schema.get("additionalProperties") is False:
            extra = sorted(set(value) - set(props))
            if extra:
                raise SchemaError(f"{where} : champ inattendu « {extra[0]} »")
        for key, sub in props.items():
            if key in value:
                validate(value[key], sub, f"{where}.{key}")
