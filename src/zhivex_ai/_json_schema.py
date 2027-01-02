"""Dependency-free validation for the common JSON Schema keywords.

Keywords outside this subset, malformed keywords and unresolvable references
are ignored, so a schema this validator only partly understands never rejects
a value the full schema would accept.
"""

from __future__ import annotations

from typing import Any, TypeGuard
from urllib.parse import unquote

from .errors import ValidationError

_MAX_DEPTH = 64
_TYPES = {"object", "array", "string", "integer", "number", "boolean", "null"}


class _SchemaValidationError(ValidationError, ValueError):
    """Schema mismatch that remains catchable as ``ValueError``."""


def validate_json_schema(value: Any, schema: dict[str, Any]) -> None:
    _Validator(schema).check(value, schema, "$", 0)


def _is_number(value: Any) -> TypeGuard[float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_json(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, dict, list, tuple))


def _matches_type(value: Any, kind: str) -> bool:
    if kind == "object":
        return isinstance(value, dict)
    if kind == "array":
        return isinstance(value, (list, tuple))
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "null":
        return value is None
    if kind == "integer":
        return _is_number(value) and (isinstance(value, int) or value.is_integer())
    return _is_number(value)


def _equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right, strict=True))
    return bool(left == right)


def _fail(path: str, message: str) -> None:
    raise _SchemaValidationError(f"{path}: {message}")


def _bounds(path: str, schema: dict[str, Any], size: float, low: str, high: str, unit: str) -> None:
    minimum, maximum = schema.get(low), schema.get(high)
    if _is_number(minimum) and size < minimum:
        _fail(path, f"{unit} must be at least {minimum}")
    if _is_number(maximum) and size > maximum:
        _fail(path, f"{unit} must be at most {maximum}")


class _Validator:
    def __init__(self, root: dict[str, Any]) -> None:
        self.root = root

    def resolve(self, ref: Any) -> Any:
        if not isinstance(ref, str) or not (ref == "#" or ref.startswith("#/")):
            return True
        node: Any = self.root
        for token in unquote(ref[2:]).split("/") if ref != "#" else []:
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, dict) or token not in node:
                return True
            node = node[token]
        return node

    def matches(self, value: Any, schema: Any, path: str, depth: int) -> bool:
        try:
            self.check(value, schema, path, depth)
        except _SchemaValidationError:
            return False
        return True

    def check(self, value: Any, schema: Any, path: str, depth: int) -> None:
        if depth > _MAX_DEPTH or not _is_json(value):
            return
        if schema is False:
            _fail(path, "no value is allowed here")
        if not isinstance(schema, dict):
            return
        if value is None and schema.get("nullable") is True:
            return
        depth += 1
        if "$ref" in schema:
            self.check(value, self.resolve(schema["$ref"]), path, depth)

        declared = schema.get("type")
        kinds = [declared] if isinstance(declared, str) else declared
        if isinstance(kinds, list) and kinds:
            kinds = [kind.lower() for kind in kinds if isinstance(kind, str)]
            if kinds and all(kind in _TYPES for kind in kinds) and not any(_matches_type(value, kind) for kind in kinds):
                _fail(path, f"expected {' or '.join(kinds)}")

        options = schema.get("enum")
        if isinstance(options, (list, tuple)) and not any(_equal(value, option) for option in options):
            _fail(path, "value is not one of the allowed enum values")
        if "const" in schema and not _equal(value, schema["const"]):
            _fail(path, "value does not match the required constant")

        if isinstance(value, dict):
            self.check_object(value, schema, path, depth)
        elif isinstance(value, (list, tuple)):
            self.check_array(value, schema, path, depth)
        elif isinstance(value, str):
            _bounds(path, schema, len(value), "minLength", "maxLength", "length")
        elif _is_number(value):
            _bounds(path, schema, value, "minimum", "maximum", "value")
            low, high = schema.get("exclusiveMinimum"), schema.get("exclusiveMaximum")
            # Draft 4 uses booleans that modify minimum and maximum.
            if low is True:
                low = schema.get("minimum")
            if high is True:
                high = schema.get("maximum")
            if _is_number(low) and value <= low:
                _fail(path, f"value must be greater than {low}")
            if _is_number(high) and value >= high:
                _fail(path, f"value must be less than {high}")

        every = schema.get("allOf")
        if isinstance(every, list):
            for branch in every:
                self.check(value, branch, path, depth)
        # oneOf is checked like anyOf: ignored keywords can make several
        # otherwise exclusive branches appear to match.
        for key in ("anyOf", "oneOf"):
            branches = schema.get(key)
            if isinstance(branches, list) and branches and not any(self.matches(value, b, path, depth) for b in branches):
                _fail(path, f"value matches none of the {key} schemas")

    def check_object(self, value: dict[Any, Any], schema: dict[str, Any], path: str, depth: int) -> None:
        properties = schema.get("properties")
        properties = properties if isinstance(properties, dict) else {}
        required = schema.get("required")
        required = [name for name in required if isinstance(name, str)] if isinstance(required, (list, tuple)) else []
        for name in required:
            if name not in value:
                _fail(path, f'missing required property "{name}"')
        _bounds(path, schema, len(value), "minProperties", "maxProperties", "property count")
        extra = True if "patternProperties" in schema else schema.get("additionalProperties", True)
        for name, item in value.items():
            child = f"{path}.{name}"
            if name in properties:
                # Strict-mode adapters let models send null for optional properties.
                if item is None and name not in required:
                    continue
                self.check(item, properties[name], child, depth)
            elif extra is False:
                _fail(child, "additional property is not allowed")
            else:
                self.check(item, extra, child, depth)

    def check_array(self, value: list[Any] | tuple[Any, ...], schema: dict[str, Any], path: str, depth: int) -> None:
        _bounds(path, schema, len(value), "minItems", "maxItems", "item count")
        items = schema.get("items", True)
        prefix = schema.get("prefixItems")
        if isinstance(items, list):
            prefix, items = items, schema.get("additionalItems", True)
        prefix = prefix if isinstance(prefix, list) else []
        for index, item in enumerate(value):
            self.check(item, prefix[index] if index < len(prefix) else items, f"{path}[{index}]", depth)
