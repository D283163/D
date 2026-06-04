from pathlib import Path
from uuid import uuid4
import shutil

from backend.utils.config import UPLOAD_DIR


def save_upload_file(upload_file) -> Path:
    suffix = Path(upload_file.filename).suffix
    safe_name = f"{uuid4().hex}{suffix}"
    target = UPLOAD_DIR / safe_name

    with target.open("wb") as f:
        shutil.copyfileobj(upload_file.file, f)

    return target


def list_files(base_dir: str | Path) -> list[str]:
    base = Path(base_dir)
    if not base.exists():
        return []
    return [str(p) for p in base.rglob("*") if p.is_file()]
