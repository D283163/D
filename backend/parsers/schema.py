from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4


@dataclass
class ParsedDocument:
    source_path: str
    file_type: str
    file_id: str = field(default_factory=lambda: uuid4().hex)
    text_chunks: list[dict] = field(default_factory=list)
    images: list[dict] = field(default_factory=list)
    tables: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
