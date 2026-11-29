"""Keep strings that identify the operator's machine out of records and logs.

The repository is public. A server can echo a local model path or its own
address in every chunk, and the stream log stores those chunks verbatim.
"""

import json
from pathlib import Path
from urllib.parse import urlsplit

from .analyze import REASONING_FIELDS, parse_chunk


def needles(base_url: str) -> dict[str, str]:
    return {"home directory": str(Path.home()), "server address": urlsplit(base_url).hostname or ""}


def leaks(text: str, private: dict[str, str]) -> list[str]:
    """Return the kinds of private string that text holds, never the strings."""
    return [kind for kind, needle in private.items() if needle and needle in text]


def text_outside_deltas(lines: list[tuple[float, str]]) -> str:
    """The response without the text that the model generated.

    Generated text is left out because a model can write "localhost" in an
    answer, and that is not a leak.
    """
    parts = []
    for _, line in lines:
        chunk = parse_chunk(line)
        if chunk is None:
            parts.append(line)
            continue
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta")
            if isinstance(delta, dict):
                choice["delta"] = {k: v for k, v in delta.items() if k not in ("content", *REASONING_FIELDS)}
        parts.append(json.dumps(chunk, ensure_ascii=False))
    return "\n".join(parts)
