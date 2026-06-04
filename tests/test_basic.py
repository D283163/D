from backend.utils.text_utils import chunk_text


def test_chunk_text():
    chunks = chunk_text("hello world " * 100, chunk_size=50, overlap=10)
    assert len(chunks) > 1
