"""Lesson materials: reading user files and fitting them into the LLM context."""

from .library import MaterialsLibrary, MaterialsSnapshot
from .loader import SUPPORTED_EXTENSIONS, MaterialFile, MaterialSection, read_material
from .render import MaterialsContext, estimate_tokens, render_materials

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "MaterialFile",
    "MaterialSection",
    "MaterialsContext",
    "MaterialsLibrary",
    "MaterialsSnapshot",
    "estimate_tokens",
    "read_material",
    "render_materials",
]
