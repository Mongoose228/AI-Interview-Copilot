"""Fit materials into the LLM context with source markers."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from .loader import MaterialFile, MaterialSection

_CYRILLIC = re.compile(r"[Ѐ-ӿ]")


def estimate_tokens(text: str) -> int:
    """Conservative token estimate: Cyrillic costs about twice as much as Latin."""
    cyrillic = len(_CYRILLIC.findall(text))
    other = len(text) - cyrillic
    return math.ceil(cyrillic / 2.5 + other / 4)


def source_label(section: MaterialSection) -> str:
    return f"{section.source}, {section.location}" if section.location else section.source


@dataclass(frozen=True)
class MaterialsContext:
    text: str  # what goes into the system prompt
    tokens: int  # estimated tokens of ``text``
    total_tokens: int  # estimated tokens of all materials
    files_included: int
    files_total: int
    truncated: bool  # some materials didn't fit into the budget
    search: bool = False  # questions get BM25-selected chunks instead of ``text``


def render_materials(files: Sequence[MaterialFile], budget_tokens: int) -> MaterialsContext:
    """All sections, each under a ``[Джерело: …]`` marker, until the budget runs out.

    Files keep their order; a section that doesn't fit ends the context (the next
    ones are not squeezed in out of order).
    """
    blocks: list[str] = []
    used = 0
    total = 0
    included: set[str] = set()
    truncated = False
    for file in files:
        for section in file.sections:
            block = f"[Джерело: {source_label(section)}]\n{section.text}"
            cost = estimate_tokens(block) + 1
            total += cost
            if truncated or used + cost > budget_tokens:
                truncated = True
                continue
            blocks.append(block)
            used += cost
            included.add(file.name)
    return MaterialsContext(
        text="\n\n".join(blocks),
        tokens=used,
        total_tokens=total,
        files_included=len(included),
        files_total=sum(1 for f in files if f.sections),
        truncated=truncated,
    )
