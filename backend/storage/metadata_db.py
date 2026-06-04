class MetadataDB:
    def __init__(self):
        self.files = {}

    def add_file(self, file_id: str, metadata: dict):
        self.files[file_id] = metadata

    def get_file(self, file_id: str) -> dict | None:
        return self.files.get(file_id)


GLOBAL_METADATA_DB = MetadataDB()
