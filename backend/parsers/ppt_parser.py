from pathlib import Path

from backend.utils.text_utils import chunk_text


def parse_ppt(path: str | Path) -> dict:
    path = Path(path)
    try:
        from pptx import Presentation
    except Exception as e:
        return {"status": "missing_dependency", "error": str(e), "text_chunks": []}

    prs = Presentation(str(path))
    text_chunks = []
    for slide_idx, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                texts.append(shape.text)
        slide_text = "\n".join(texts)
        for i, c in enumerate(chunk_text(slide_text)):
            text_chunks.append({
                "chunk_id": f"{path.stem}_slide_{slide_idx+1}_text_{i}",
                "content": c,
                "source": str(path),
                "page": slide_idx + 1,
                "modality": "text",
            })

    return {"status": "ok", "text_chunks": text_chunks, "images": [], "tables": []}
