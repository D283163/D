from pathlib import Path

from backend.parsers.document_parser import parse_document
from backend.rag.multimodal_rag import GLOBAL_RAG_ENGINE


def main():
    data_dir = Path("datasets/sample_docs")
    for path in data_dir.glob("*"):
        if path.is_file():
            parsed = parse_document(path)
            GLOBAL_RAG_ENGINE.ingest_parsed_document(parsed)
            print(f"indexed: {path}")

    print("Index built in memory. Run this inside app process for persistent usage.")


if __name__ == "__main__":
    main()
