from pathlib import Path


def parse_code_repo(repo_path: str | Path) -> list[dict]:
    repo = Path(repo_path)
    results = []
    for path in repo.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".cpp", ".c", ".go", ".rs", ".md"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        results.append({
            "path": str(path),
            "relative_path": str(path.relative_to(repo)),
            "content": text,
            "num_chars": len(text),
        })
    return results
