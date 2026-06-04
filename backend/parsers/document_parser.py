from pathlib import Path

from backend.parsers.schema import ParsedDocument
from backend.utils.text_utils import chunk_text
from backend.parsers.pdf_parser import parse_pdf
from backend.parsers.docx_parser import parse_docx
from backend.parsers.ppt_parser import parse_ppt
from backend.parsers.excel_parser import parse_excel


IMAGE_EXTS = {"jpg", "jpeg", "png", "webp", "bmp"}


def parse_document(path: str | Path) -> ParsedDocument:
    path = Path(path)
    suffix = path.suffix.lower().lstrip(".")
    parsed = ParsedDocument(
        source_path=str(path),
        file_type=suffix or "unknown",
        metadata={"filename": path.name},
    )

    if suffix in IMAGE_EXTS:
        parsed.images = [{
            "image_id": f"{parsed.file_id}_image_0",
            "path": str(path),
            "caption": path.stem.replace("_", " "),
            "source": str(path),
            "page": None,
            "modality": "image",
        }]
        return parsed

    if suffix == "pdf":
        data = parse_pdf(path)
        parsed.text_chunks = _with_file_id(data.get("text_chunks", []), parsed.file_id)
        parsed.images = _with_file_id(data.get("images", []), parsed.file_id)
        parsed.tables = data.get("tables", [])
        parsed.metadata["parser_status"] = data.get("status")
        return parsed

    if suffix in {"docx"}:
        data = parse_docx(path)
        parsed.text_chunks = _with_file_id(data.get("text_chunks", []), parsed.file_id)
        parsed.images = data.get("images", [])
        parsed.tables = data.get("tables", [])
        parsed.metadata["parser_status"] = data.get("status")
        return parsed

    if suffix in {"pptx"}:
        data = parse_ppt(path)
        parsed.text_chunks = _with_file_id(data.get("text_chunks", []), parsed.file_id)
        parsed.images = data.get("images", [])
        parsed.tables = data.get("tables", [])
        parsed.metadata["parser_status"] = data.get("status")
        return parsed

    if suffix in {"xlsx", "xls"}:
        data = parse_excel(path)
        content = str(data)[:10000]
        parsed.tables = [{
            "table_id": f"{parsed.file_id}_table_0",
            "content": content,
            "source": str(path),
            "modality": "table",
        }]
        parsed.text_chunks = [
            {
                "chunk_id": f"{parsed.file_id}_excel_text_{i}",
                "content": c,
                "source": str(path),
                "page": None,
                "modality": "text",
            }
            for i, c in enumerate(chunk_text(content))
        ]
        return parsed

    if suffix in {"txt", "md", "py", "js", "ts", "java", "cpp", "c", "json", "yaml", "yml", "log"}:
        text = path.read_text(encoding="utf-8", errors="ignore")
        chunks = chunk_text(text)
        parsed.text_chunks = [
            {
                "chunk_id": f"{parsed.file_id}_text_{i}",
                "content": c,
                "source": str(path),
                "page": None,
                "modality": "text",
            }
            for i, c in enumerate(chunks)
        ]
        return parsed

    parsed.text_chunks = [{
        "chunk_id": f"{parsed.file_id}_placeholder_0",
        "content": f"文件 {path.name} 已上传，但当前暂不支持 {suffix} 类型解析。",
        "source": str(path),
        "page": None,
        "modality": "text",
    }]
    return parsed


def _with_file_id(items: list[dict], file_id: str) -> list[dict]:
    out = []
    for idx, item in enumerate(items):
        item = dict(item)
        if "chunk_id" in item and not item["chunk_id"].startswith(file_id):
            item["chunk_id"] = f"{file_id}_{item['chunk_id']}"
        if "image_id" in item and not item["image_id"].startswith(file_id):
            item["image_id"] = f"{file_id}_{item['image_id']}"
        out.append(item)
    return out
