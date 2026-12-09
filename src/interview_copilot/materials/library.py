"""The materials folder: scan, extract (with an on-disk cache), add files."""

from __future__ import annotations

import json
import shutil
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ..logging_config import logger
from .loader import (
    SUPPORTED_EXTENSIONS,
    MaterialFile,
    MaterialReadError,
    MaterialSection,
    read_material,
)

_CACHE_DIR = ".cache"
_CACHE_FILE = "extracted.json"
_CACHE_VERSION = 1


@dataclass(frozen=True)
class MaterialsSnapshot:
    files: tuple[MaterialFile, ...] = ()
    # (file name, message) for files that failed or were read only partly.
    problems: tuple[tuple[str, str], ...] = ()
    skipped: tuple[str, ...] = field(default=())  # unsupported formats

    @property
    def text(self) -> str:
        return "\n\n".join(s.text for f in self.files for s in f.sections)

    @property
    def is_empty(self) -> bool:
        return not any(f.sections for f in self.files)


class MaterialsLibrary:
    """Reads every supported file under ``root`` (subfolders included).

    Extracted text is cached by path, size and modification time, so PDFs are
    parsed once rather than on every start.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def _cache_path(self) -> Path:
        return self.root / _CACHE_DIR / _CACHE_FILE

    def _material_paths(self) -> tuple[list[Path], list[str]]:
        found: list[Path] = []
        skipped: list[str] = []
        for path in sorted(self.root.rglob("*")):
            rel = path.relative_to(self.root)
            if not path.is_file() or rel.parts[0] == _CACHE_DIR:
                continue
            if path.name.startswith(("~$", ".")):  # Office lock files, hidden files
                continue
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                found.append(path)
            else:
                skipped.append(rel.as_posix())
        return found, skipped

    def load(self) -> MaterialsSnapshot:
        """Scan the folder; safe to call from any thread (calls are serialized)."""
        with self._lock:
            return self._load()

    def _load(self) -> MaterialsSnapshot:
        paths, skipped = self._material_paths()
        cache = self._read_cache()
        new_cache: dict[str, dict] = {}
        files: list[MaterialFile] = []
        problems: list[tuple[str, str]] = []
        for path in paths:
            name = path.relative_to(self.root).as_posix()
            stat = path.stat()
            key = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            cached = cache.get(name)
            material = None
            if cached and cached.get("key") == key:
                material = _from_cache(name, cached)
            if material is None:
                try:
                    material = read_material(path, name)
                except MaterialReadError as e:
                    logger.warning(f"[Materials] {e}")
                    problems.append((name, str(e)))
                    continue
            new_cache[name] = {"key": key, **_to_cache(material)}
            files.append(material)
            if material.warning:
                problems.append((name, material.warning))
        if new_cache != cache:
            self._write_cache(new_cache)
        logger.info(
            f"[Materials] {len(files)} file(s), {sum(f.chars for f in files)} chars, "
            f"{len(problems)} problem(s), {len(skipped)} unsupported"
        )
        return MaterialsSnapshot(tuple(files), tuple(problems), tuple(skipped))

    def add_files(self, sources: Iterable[str | Path]) -> list[str]:
        """Copy files into the folder (renaming on a name clash); returns new names."""
        added = []
        with self._lock:
            for src in map(Path, sources):
                if src.suffix.lower() not in SUPPORTED_EXTENSIONS or not src.is_file():
                    continue
                if src.resolve().parent == self.root.resolve():
                    continue  # already in the folder
                dest = self.root / src.name
                n = 2
                while dest.exists():
                    dest = self.root / f"{src.stem} ({n}){src.suffix}"
                    n += 1
                shutil.copy2(src, dest)
                added.append(dest.name)
        return added

    # --- cache -------------------------------------------------------------------

    def _read_cache(self) -> dict[str, dict]:
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict) or data.get("version") != _CACHE_VERSION:
            return {}
        files = data.get("files")
        return files if isinstance(files, dict) else {}

    def _write_cache(self, files: dict[str, dict]) -> None:
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._cache_path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"version": _CACHE_VERSION, "files": files}, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp.replace(self._cache_path)
        except OSError as e:
            logger.warning(f"[Materials] cache not saved: {e}")


def _to_cache(material: MaterialFile) -> dict:
    return {
        "warning": material.warning,
        "sections": [[s.location, s.text] for s in material.sections],
    }


def _from_cache(name: str, cached: dict) -> MaterialFile | None:
    try:
        sections = tuple(
            MaterialSection(name, str(location), str(text))
            for location, text in cached["sections"]
        )
        return MaterialFile(name, sections, cached.get("warning"))
    except (KeyError, TypeError, ValueError):
        return None
