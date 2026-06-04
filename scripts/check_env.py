def check_import(name: str):
    try:
        __import__(name)
        print(f"OK   {name}")
    except Exception as e:
        print(f"MISS {name}: {e}")


def main():
    for name in [
        "fastapi",
        "cv2",
        "numpy",
        "PIL",
        "ultralytics",
        "torch",
        "transformers",
        "qdrant_client",
        "paddleocr",
        "fitz",
        "docx",
        "pptx",
        "segment_anything",
    ]:
        check_import(name)


if __name__ == "__main__":
    main()
