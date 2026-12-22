"""Tool implementations for the MCP server.

Pure standard library. Each tool is a plain function taking a dict of
arguments and returning a string; the server wraps the string in MCP
``content`` blocks. Raising ``ValueError`` signals a tool-level error,
which the server reports with ``isError: true`` (per the MCP spec, tool
execution errors are results, not JSON-RPC protocol errors).
"""

from __future__ import annotations

import ast
import math
import operator
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------------------
# calculator: safe arithmetic via AST walking (no eval)
# --------------------------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("only numeric literals are allowed")
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise ValueError(f"unknown name: {node.id}")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _FUNCTIONS.get(node.func.id)
        if fn is None:
            raise ValueError(f"unknown function: {node.func.id}")
        if node.keywords:
            raise ValueError("keyword arguments are not allowed")
        return fn(*[_eval_node(arg) for arg in node.args])
    raise ValueError(f"disallowed expression element: {type(node).__name__}")


def calculator(args: dict) -> str:
    expression = args.get("expression")
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("'expression' (string) is required")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression: {exc.msg}") from exc
    try:
        result = _eval_node(tree)
    except ZeroDivisionError:
        raise ValueError("division by zero") from None
    if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
        result = int(result)
    return f"{expression.strip()} = {result}"


# --------------------------------------------------------------------------
# summarize_text: extractive summarization by word-frequency scoring
# --------------------------------------------------------------------------

_STOPWORDS = set(
    "a an the and or but if then else of at by for with about into through "
    "after over between out against during without before under around among "
    "is are was were be been being have has had do does did will would shall "
    "should can could may might must i you he she it we they this that these "
    "those as in on to from not no so than too very".split()
)


def summarize_text(args: dict) -> str:
    text = args.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("'text' (string) is required")
    max_sentences = args.get("max_sentences", 3)
    if not isinstance(max_sentences, int) or max_sentences < 1:
        raise ValueError("'max_sentences' must be a positive integer")

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    words = [w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in _STOPWORDS]
    freq = Counter(words)
    if not freq:
        return " ".join(sentences[:max_sentences])
    peak = max(freq.values())

    def score(sentence: str) -> float:
        tokens = [w for w in re.findall(r"[a-z0-9']+", sentence.lower()) if w not in _STOPWORDS]
        if not tokens:
            return 0.0
        return sum(freq[w] / peak for w in tokens) / math.sqrt(len(tokens))

    ranked = sorted(range(len(sentences)), key=lambda i: score(sentences[i]), reverse=True)
    chosen = sorted(ranked[:max_sentences])  # restore original order
    return " ".join(sentences[i] for i in chosen)


# --------------------------------------------------------------------------
# search_files: filename + content search inside a sandboxed workspace
# --------------------------------------------------------------------------

_MAX_FILE_BYTES = 1_000_000


def default_workspace() -> Path:
    env = os.environ.get("MCP_WORKSPACE")
    if env:
        return Path(env).expanduser().resolve()
    # <project>/workspace, relative to this file: src/mcp_server/tools.py
    return (Path(__file__).resolve().parents[2] / "workspace").resolve()


def search_files(args: dict, workspace: Path | None = None) -> str:
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("'query' (string) is required")
    limit = args.get("limit", 20)
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("'limit' must be a positive integer")

    root = (workspace or default_workspace()).resolve()
    if not root.is_dir():
        raise ValueError(f"workspace directory does not exist: {root}")

    needle = query.lower()
    hits: list[str] = []
    for path in sorted(root.rglob("*")):
        if len(hits) >= limit:
            break
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root)
        if needle in rel.as_posix().lower():
            hits.append(f"{rel.as_posix()}  (filename match)")
            continue
        try:
            if path.stat().st_size > _MAX_FILE_BYTES:
                continue
            content = path.read_text(encoding="utf-8", errors="strict")
        except (OSError, UnicodeDecodeError):
            continue  # binary or unreadable: skip
        for lineno, line in enumerate(content.splitlines(), start=1):
            if needle in line.lower():
                hits.append(f"{rel.as_posix()}:{lineno}: {line.strip()[:160]}")
                break

    if not hits:
        return f"No matches for {query!r} in workspace {root}"
    return "\n".join(hits)


# --------------------------------------------------------------------------
# current_time
# --------------------------------------------------------------------------


def current_time(args: dict) -> str:
    tz_name = args.get("timezone", "UTC")
    if not isinstance(tz_name, str):
        raise ValueError("'timezone' must be a string")
    if tz_name.upper() == "UTC":
        tz = timezone.utc
    elif tz_name.lower() == "local":
        tz = datetime.now().astimezone().tzinfo
    else:
        try:
            from zoneinfo import ZoneInfo

            tz = ZoneInfo(tz_name)
        except Exception:
            raise ValueError(
                f"unknown timezone {tz_name!r} (try 'UTC', 'local', or an IANA name like 'Asia/Kolkata')"
            ) from None
    now = datetime.now(tz)
    return now.strftime("%Y-%m-%d %H:%M:%S %Z (UTC%z)") + f"  |  ISO: {now.isoformat()}"


# --------------------------------------------------------------------------
# convert_units
# --------------------------------------------------------------------------

# factor to the category's base unit
_UNITS: dict[str, dict[str, float]] = {
    "length": {  # base: metre
        "mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0,
        "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344,
    },
    "mass": {  # base: kilogram
        "mg": 1e-6, "g": 0.001, "kg": 1.0, "t": 1000.0,
        "oz": 0.028349523125, "lb": 0.45359237,
    },
    "volume": {  # base: litre
        "ml": 0.001, "l": 1.0, "gal": 3.785411784, "cup": 0.2365882365,
    },
    "speed": {  # base: metre/second
        "m/s": 1.0, "km/h": 1000 / 3600, "mph": 0.44704, "knot": 0.514444,
    },
    "data": {  # base: byte
        "b": 1.0, "kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12,
        "kib": 1024.0, "mib": 1024.0**2, "gib": 1024.0**3,
    },
    "time": {  # base: second
        "ms": 0.001, "s": 1.0, "min": 60.0, "h": 3600.0, "day": 86400.0,
    },
}
_TEMPERATURES = {"c", "f", "k"}


def _convert_temperature(value: float, src: str, dst: str) -> float:
    celsius = {"c": value, "f": (value - 32) * 5 / 9, "k": value - 273.15}[src]
    return {"c": celsius, "f": celsius * 9 / 5 + 32, "k": celsius + 273.15}[dst]


def convert_units(args: dict) -> str:
    value = args.get("value")
    src = args.get("from_unit")
    dst = args.get("to_unit")
    if not isinstance(value, (int, float)):
        raise ValueError("'value' (number) is required")
    if not isinstance(src, str) or not isinstance(dst, str):
        raise ValueError("'from_unit' and 'to_unit' (strings) are required")
    src, dst = src.lower(), dst.lower()

    if src in _TEMPERATURES and dst in _TEMPERATURES:
        result = _convert_temperature(float(value), src, dst)
        return f"{value} °{src.upper()} = {result:.6g} °{dst.upper()}"

    for category, units in _UNITS.items():
        if src in units and dst in units:
            result = float(value) * units[src] / units[dst]
            return f"{value} {src} = {result:.6g} {dst}  ({category})"

    known = sorted({u for units in _UNITS.values() for u in units} | _TEMPERATURES)
    raise ValueError(
        f"cannot convert {src!r} to {dst!r}; units must share a category. Known units: {', '.join(known)}"
    )


# --------------------------------------------------------------------------
# Registry: name -> (description, inputSchema, function)
# --------------------------------------------------------------------------

TOOLS: dict[str, dict] = {
    "calculator": {
        "description": "Evaluate an arithmetic expression safely. Supports + - * / // % **, parentheses, pi/e/tau, and sqrt/abs/round/min/max/sin/cos/tan/log/log10/exp/floor/ceil.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "e.g. '(3 + 4) * sqrt(16)'"}
            },
            "required": ["expression"],
        },
        "fn": calculator,
    },
    "summarize_text": {
        "description": "Extractive summary: picks the highest-scoring sentences from the given text (word-frequency scoring, no LLM needed).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The text to summarize"},
                "max_sentences": {"type": "integer", "minimum": 1, "default": 3},
            },
            "required": ["text"],
        },
        "fn": summarize_text,
    },
    "search_files": {
        "description": "Search filenames and text content inside the server's sandboxed workspace directory. Returns matching paths and lines.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Case-insensitive search text"},
                "limit": {"type": "integer", "minimum": 1, "default": 20},
            },
            "required": ["query"],
        },
        "fn": search_files,
    },
    "current_time": {
        "description": "Current date and time. Timezone: 'UTC' (default), 'local', or an IANA name like 'Asia/Kolkata'.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "timezone": {"type": "string", "default": "UTC"}
            },
        },
        "fn": current_time,
    },
    "convert_units": {
        "description": "Convert between units of length, mass, volume, speed, data, time, or temperature (c/f/k).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "value": {"type": "number"},
                "from_unit": {"type": "string", "description": "e.g. 'km', 'lb', 'c'"},
                "to_unit": {"type": "string", "description": "e.g. 'mi', 'kg', 'f'"},
            },
            "required": ["value", "from_unit", "to_unit"],
        },
        "fn": convert_units,
    },
}
