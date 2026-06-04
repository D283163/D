from pathlib import Path

from backend.utils.text_utils import chunk_text


def parse_docx(path: str | Path) -> dict:
    path = Path(path)
    try:
        from docx import Document
    except Exception as e:
        return {"status": "missing_dependency", "error": str(e), "text_chunks": []}

    doc = Document(str(path))
    text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    chunks = chunk_text(text)
    return {
        "status": "ok",
        "text_chunks": [
            {
                "chunk_id": f"{path.stem}_docx_text_{i}",
                "content": c,
                "source": str(path),
                "page": None,
                "modality": "text",
            }
            for i, c in enumerate(chunks)
        ],
        "images": [],
        "tables": [],
    }
