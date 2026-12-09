
from src.config import (
    KB,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

from src.rag.document_loader import (
    load_markdown_documents
)

from src.rag.chunking import make_chunks

from src.rag.vector_store import PolicyVectorStore


def main():

    documents = load_markdown_documents(KB)

    chunks = make_chunks(
        documents,
        CHUNK_SIZE,
        CHUNK_OVERLAP
    )

    store = PolicyVectorStore()

    store.rebuild(chunks)

    print(
        f"Loaded {len(documents)} policy documents"
    )

    print(
        f"Created {len(chunks)} chunks"
    )

    print(
        "Chroma collection:",
        store.collection.name
    )


if __name__ == "__main__":
    main()
