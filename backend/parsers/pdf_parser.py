from pathlib import Path

from backend.utils.text_utils import chunk_text


def parse_pdf(path: str | Path, render_pages: bool = True) -> dict:
    path = Path(path)
    try:
        import fitz  # PyMuPDF
    except Exception as e:
        return {
            "status": "missing_dependency",
            "error": f"PyMuPDF not installed: {e}",
            "text_chunks": [],
            "images": [],
            "tables": [],
        }

    doc = fitz.open(str(path))
    text_chunks = []
    images = []
    screenshot_dir = path.with_suffix("")
    screenshot_dir.mkdir(parents=True, exist_ok=True)

    for page_idx, page in enumerate(doc):
        text = page.get_text("text") or ""
        for i, chunk in enumerate(chunk_text(text)):
            text_chunks.append({
                "chunk_id": f"{path.stem}_p{page_idx+1}_text_{i}",
                "content": chunk,
                "source": str(path),
                "page": page_idx + 1,
                "modality": "text",
            })

        if render_pages:
            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
            image_path = screenshot_dir / f"page_{page_idx+1}.png"
            pix.save(str(image_path))
            images.append({
                "image_id": f"{path.stem}_p{page_idx+1}_screenshot",
                "path": str(image_path),
                "caption": text[:500],
                "source": str(path),
                "page": page_idx + 1,
                "modality": "image",
            })

    return {
        "status": "ok",
        "text_chunks": text_chunks,
        "images": images,
        "tables": [],
    }
