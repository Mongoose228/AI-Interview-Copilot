"""Retrieval quality of the materials search: does the answering section come up?

A pairs file is JSON: {"pairs": [{"query": "...", "source": "file.md",
"location": "heading or с. N"}]}; ``location`` may be omitted to accept any part
of the file.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..materials import MaterialsLibrary
from ..materials.search import Analyzer, MaterialsIndex, weighted_query

DEFAULT_RETRIEVAL_SET = Path(__file__).resolve().parents[3] / "testdata" / "retrieval_uk"
ANALYZERS: tuple[Analyzer, ...] = ("stem", "trunc5", "ngram4")


def load_pairs(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["pairs"]


def _hit(chunk, pair: dict) -> bool:
    if chunk.source != pair["source"]:
        return False
    return not pair.get("location") or chunk.location == pair["location"]


def evaluate(index: MaterialsIndex, pairs: list[dict], k: int = 5) -> dict:
    """recall@1, recall@k and MRR of the first matching chunk."""
    ranks = []
    misses = []
    for pair in pairs:
        results = index.search(weighted_query(pair["query"]), k=k)
        rank = next((i for i, (chunk, _) in enumerate(results, 1) if _hit(chunk, pair)), None)
        ranks.append(rank)
        if rank is None:
            misses.append(pair["query"])
    n = len(pairs) or 1
    return {
        "analyzer": index.analyzer,
        "chunks": len(index),
        "pairs": len(pairs),
        "recall@1": sum(r == 1 for r in ranks) / n,
        f"recall@{k}": sum(r is not None for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "misses": misses,
    }


def compare_analyzers(
    materials_dir: Path, pairs_path: Path, k: int = 5, max_chars: int = 1400
) -> list[dict]:
    files = MaterialsLibrary(materials_dir).load().files
    pairs = load_pairs(pairs_path)
    return [
        evaluate(MaterialsIndex(files, analyzer=a, max_chars=max_chars), pairs, k)
        for a in ANALYZERS
    ]
