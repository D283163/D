from fastapi import APIRouter, UploadFile, File

from backend.utils.file_utils import save_upload_file
from backend.parsers.document_parser import parse_document
from backend.rag.multimodal_rag import GLOBAL_RAG_ENGINE

router = APIRouter()


@router.post("/")
def upload_file(file: UploadFile = File(...)):
    path = save_upload_file(file)
    parsed = parse_document(path)
    GLOBAL_RAG_ENGINE.ingest_parsed_document(parsed)

    return {
        "filename": file.filename,
        "stored_path": str(path),
        "parsed": {
            "file_id": parsed.file_id,
            "file_type": parsed.file_type,
            "num_text_chunks": len(parsed.text_chunks),
            "num_images": len(parsed.images),
            "num_tables": len(parsed.tables),
        },
        "message": "file uploaded and indexed",
    }
