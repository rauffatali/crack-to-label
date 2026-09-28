"""Fast indented JSON serialization with output identical to ``json.dumps``.

On Python < 3.14 any ``indent`` forces the pure-Python encoder, and
``json.dump`` issues one ``write()`` per token. For large COCO / METADATA
files (tens of MB of polygon coordinates) that dominates save time. This
encoder emits the exact same text as ``json.dumps(obj, indent=...)`` with
default separators, but joins homogeneous numeric lists (polygon
coordinates) in bulk and writes the result once.
"""

from __future__ import annotations

import json
from json.encoder import INFINITY, encode_basestring, encode_basestring_ascii
from typing import Any, Callable, IO, List, Sequence

_float_repr = float.__repr__
_int_repr = int.__repr__


def _floatstr(value: float) -> str:
    # Mirrors json.encoder's floatstr with allow_nan=True.
    if value != value:
        return "NaN"
    if value == INFINITY:
        return "Infinity"
    if value == -INFINITY:
        return "-Infinity"
    return _float_repr(value)


def _number_str(value: Any) -> str:
    return _int_repr(value) if type(value) is int else _floatstr(value)


def _numeric_list_body(items: Sequence[Any], separator: str) -> str | None:
    """Join a list of plain ints/floats, or return None if it is not one."""
    kinds = set(map(type, items))
    if kinds == {float}:
        text = separator.join(map(_float_repr, items))
        # repr() spells non-finite values "nan"/"inf"; json spells them differently.
        if "n" in text:
            return separator.join(map(_floatstr, items))
        return text
    if kinds == {int}:
        return separator.join(map(_int_repr, items))
    if kinds == {int, float}:
        return separator.join(map(_number_str, items))
    return None


def _point_list_body(items: Sequence[Any], indent: str, level: int, separator: str) -> str | None:
    """Join a list of numeric lists (e.g. polygon points), or return None."""
    inner = "\n" + indent * (level + 2)
    child_separator = "," + inner
    close = "\n" + indent * (level + 1) + "]"
    parts: List[str] = []
    for child in items:
        child_type = type(child)
        if child_type is not list and child_type is not tuple:
            return None
        if not child:
            parts.append("[]")
            continue
        if len(child) == 2 and type(child[0]) is float and type(child[1]) is float:
            first, second = _float_repr(child[0]), _float_repr(child[1])
            if "n" not in first and "n" not in second:
                parts.append("[" + inner + first + child_separator + second + close)
                continue
        body = _numeric_list_body(child, child_separator)
        if body is None:
            return None
        parts.append("[" + inner + body + close)
    return separator.join(parts)


def _encode_pretty(obj: Any, indent: str, encode_str: Callable[[str], str]) -> str:
    chunks: List[str] = []
    append = chunks.append

    def encode_key(key: Any) -> str:
        if isinstance(key, str):
            return encode_str(key)
        if isinstance(key, float):
            return encode_str(_floatstr(key))
        if key is True:
            return '"true"'
        if key is False:
            return '"false"'
        if key is None:
            return '"null"'
        if isinstance(key, int):
            return encode_str(_int_repr(key))
        raise TypeError(f"keys must be str, int, float, bool or None, not {type(key).__name__}")

    def encode(value: Any, level: int) -> None:
        if isinstance(value, str):
            append(encode_str(value))
        elif value is None:
            append("null")
        elif value is True:
            append("true")
        elif value is False:
            append("false")
        elif isinstance(value, int):
            append(_int_repr(value))
        elif isinstance(value, float):
            append(_floatstr(value))
        elif isinstance(value, (list, tuple)):
            if not value:
                append("[]")
                return
            inner = "\n" + indent * (level + 1)
            separator = "," + inner
            append("[" + inner)
            body = _numeric_list_body(value, separator)
            if body is None and type(value[0]) in (list, tuple):
                body = _point_list_body(value, indent, level, separator)
            if body is not None:
                append(body)
            else:
                first = True
                for item in value:
                    if first:
                        first = False
                    else:
                        append(separator)
                    encode(item, level + 1)
            append("\n" + indent * level + "]")
        elif isinstance(value, dict):
            if not value:
                append("{}")
                return
            inner = "\n" + indent * (level + 1)
            separator = "," + inner
            append("{" + inner)
            first = True
            for key, item in value.items():
                if first:
                    first = False
                else:
                    append(separator)
                append(encode_key(key))
                append(": ")
                encode(item, level + 1)
            append("\n" + indent * level + "}")
        else:
            raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    encode(obj, 0)
    return "".join(chunks)


def dumps_indented(obj: Any, *, indent: int, ensure_ascii: bool = True) -> str:
    """Return exactly ``json.dumps(obj, indent=indent, ensure_ascii=ensure_ascii)``."""
    encode_str = encode_basestring_ascii if ensure_ascii else encode_basestring
    try:
        return _encode_pretty(obj, " " * int(indent), encode_str)
    except Exception:
        # Unusual inputs (custom types, cycles, deep nesting) get the stdlib's
        # own result or error.
        return json.dumps(obj, indent=indent, ensure_ascii=ensure_ascii)


def dump_indented(obj: Any, fp: IO[str], *, indent: int, ensure_ascii: bool = True) -> None:
    """Write exactly what ``json.dump(obj, fp, indent=indent, ...)`` would write."""
    fp.write(dumps_indented(obj, indent=indent, ensure_ascii=ensure_ascii))
