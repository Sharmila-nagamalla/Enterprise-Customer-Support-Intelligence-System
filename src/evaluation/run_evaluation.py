
import json

from src.config import (
    EVAL,
    KB,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    RERANK_TOP_K
)

from src.rag.document_loader import (
    load_markdown_documents
)

from src.rag.chunking import make_chunks

from src.rag.retrieval import HybridRetriever


def main():

    query_file = EVAL / "queries.jsonl"

    queries = [
        json.loads(line)
        for line in query_file.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    documents = load_markdown_documents(
        KB
    )

    chunks = make_chunks(
        documents,
        CHUNK_SIZE,
        CHUNK_OVERLAP
    )

    retriever = HybridRetriever()

    retriever.load_bm25(
        chunks
    )

    hits = 0

    reciprocal_ranks = []

    for row in queries:

        results = retriever.retrieve(
            row["question"]
        )

        sources = [
            item["source"]
            for item in results
        ]

        expected = row["expected_source"]

        if expected in sources:

            hits += 1

            reciprocal_ranks.append(
                1 / (sources.index(expected) + 1)
            )

        else:

            reciprocal_ranks.append(0)

        print(
            "Question:",
            row["question"]
        )

        print(
            "Expected:",
            expected
        )

        print(
            "Retrieved:",
            sources
        )

        print("-" * 50)

    total = len(queries)

    if total:

        hit_rate = hits / total

        mrr = sum(reciprocal_ranks) / total

        print("Retrieval Evaluation")

        print(
            f"Hit@{RERANK_TOP_K}: {hit_rate:.3f}"
        )

        print(
            f"MRR: {mrr:.3f}"
        )


if __name__ == "__main__":
    main()
