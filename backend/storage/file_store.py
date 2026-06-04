from pathlib import Path


class FileStore:
    def __init__(self, base_dir: str = "./data/files"):
        self.base = Path(base_dir)
        self.base.mkdir(parents=True, exist_ok=True)

    def get_path(self, file_id: str) -> Path:
        return self.base / file_id
