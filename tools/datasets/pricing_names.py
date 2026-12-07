"""Public pricing names, keyed by the original simulation recipe identity."""

from functools import lru_cache
import json
from pathlib import Path
import re


@lru_cache(maxsize=1)
def registered_names() -> dict[str, str]:
    return json.loads(Path(__file__).with_suffix(".json").read_text())


def public_name(text: str) -> str:
    """Resolve complete identifiers in paths and C++ literals, preserving RNG keys."""
    names = registered_names()

    def replace(match: re.Match[str]) -> str:
        word = match.group()
        if word.startswith("generate_"):
            key = word.removeprefix("generate_")
            return "generate_" + names.get(key, key)
        return names.get(word, word)

    return re.sub(r"[a-zA-Z0-9_]+", replace, text)
