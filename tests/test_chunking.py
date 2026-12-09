
from src.rag.chunking import split_text


def test_chunking_splits_long_text():

    text = " ".join(
        f"word{i}"
        for i in range(30)
    )

    chunks = split_text(
        text,
        chunk_size=10,
        overlap=2
    )

    assert len(chunks) > 1

    assert chunks[0].startswith("word0")

    assert chunks[-1].endswith("word29")


def test_empty_text():

    assert split_text("") == []
