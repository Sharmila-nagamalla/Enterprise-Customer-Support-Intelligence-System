
def split_text(
    text,
    chunk_size=700,
    overlap=100
):

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = min(
            start + chunk_size,
            len(words)
        )

        chunk = " ".join(
            words[start:end]
        )

        chunks.append(chunk)

        if end == len(words):
            break

        start = end - overlap

    return chunks


def make_chunks(
    documents,
    chunk_size,
    overlap
):

    chunks = []

    for document in documents:

        text_chunks = split_text(
            document["text"],
            chunk_size,
            overlap
        )

        for index, text in enumerate(text_chunks):

            chunks.append({
                "id": f"{document['source']}::{index}",
                "source": document["source"],
                "chunk_index": index,
                "text": text
            })

    return chunks
