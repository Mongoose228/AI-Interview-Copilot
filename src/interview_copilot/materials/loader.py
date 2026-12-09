"""Extract text from one material file (.md, .txt, .pdf, .docx)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = (".md", ".txt", ".pdf", ".docx")

# A PDF page with less text than this is treated as a scan (no text layer).
_MIN_PAGE_CHARS = 20


@dataclass(frozen=True)
class MaterialSection:
    """A citable piece of a file: a PDF page, a DOCX/Markdown section, or a whole text."""

    source: str  # file name (relative to the materials folder)
    location: str  # "с. 3", a section heading, or "" for a whole file
    text: str


@dataclass(frozen=True)
class MaterialFile:
    name: str
    sections: tuple[MaterialSection, ...]
    warning: str | None = None  # shown to the user, e.g. a scan without text

    @property
    def chars(self) -> int:
        return sum(len(s.text) for s in self.sections)


class MaterialReadError(Exception):
    """The file could not be read at all."""


def read_material(path: Path, name: str | None = None) -> MaterialFile:
    """Read ``path``; ``name`` is how the file is cited (defaults to its file name)."""
    name = name or path.name
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise MaterialReadError(f"Неподдерживаемый формат: {ext}")
    try:
        if ext == ".pdf":
            return _read_pdf(path, name)
        if ext == ".docx":
            return _read_docx(path, name)
        text = _read_text(path)
        if ext == ".md":
            return MaterialFile(name, tuple(_markdown_sections(text, name)))
        return MaterialFile(name, _single_section(name, text))
    except MaterialReadError:
        raise
    except Exception as e:  # corrupt or locked files: report, don't crash the scan
        raise MaterialReadError(f"Не удалось прочитать {name}: {e}") from e


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("­", "")
    # Words hyphenated across a line break in PDFs: "конден-\nсатор" -> "конденсатор".
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _single_section(name: str, text: str) -> tuple[MaterialSection, ...]:
    text = clean_text(text)
    return (MaterialSection(name, "", text),) if text else ()


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


_MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")


def _markdown_sections(text: str, name: str) -> list[MaterialSection]:
    """Split on headings so answers can cite the section."""
    sections: list[MaterialSection] = []
    heading = ""
    lines: list[str] = []

    def flush() -> None:
        body = clean_text("\n".join(lines))
        if body:
            sections.append(MaterialSection(name, heading, body))

    for line in text.splitlines():
        match = _MD_HEADING.match(line)
        if match:
            flush()
            heading = _short(match.group(1))
            lines = [line]
        else:
            lines.append(line)
    flush()
    return sections


def _short(heading: str, limit: int = 80) -> str:
    heading = " ".join(heading.split())
    return heading if len(heading) <= limit else heading[: limit - 1] + "…"


def _read_pdf(path: Path, name: str) -> MaterialFile:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as e:
            raise MaterialReadError(f"{name}: PDF защищён паролем") from e
    sections = []
    empty_pages = 0
    for number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if len(text) < _MIN_PAGE_CHARS:
            empty_pages += 1
            continue
        sections.append(MaterialSection(name, f"с. {number}", text))
    warning = None
    if not sections:
        warning = "нет текстового слоя (скан?) — текст не извлечён"
    elif empty_pages:
        warning = f"страниц без текста: {empty_pages} (сканы пропущены)"
    return MaterialFile(name, tuple(sections), warning)


def _read_docx(path: Path, name: str) -> MaterialFile:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    sections: list[MaterialSection] = []
    heading = ""
    parts: list[str] = []

    def flush() -> None:
        body = clean_text("\n".join(parts))
        if body:
            sections.append(MaterialSection(name, heading, body))

    # Paragraphs and tables in document order.
    for block in document.element.body.iterchildren():
        tag = block.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(block, document)
            text = paragraph.text.strip()
            style = (paragraph.style.name if paragraph.style is not None else "") or ""
            if text and style.lower().startswith(("heading", "title", "заголовок")):
                flush()
                heading = _short(text)
                parts = [text]
            elif text:
                parts.append(text)
        elif tag == "tbl":
            table = Table(block, document)
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                # Merged cells repeat their text in python-docx: drop the repeats.
                unique = [c for i, c in enumerate(cells) if c and c not in cells[:i]]
                if unique:
                    parts.append(" | ".join(unique))
    flush()
    return MaterialFile(name, tuple(sections))
