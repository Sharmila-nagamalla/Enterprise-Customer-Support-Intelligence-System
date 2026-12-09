
from rank_bm25 import BM25Okapi

from src.config import TOP_K
from src.rag.vector_store import PolicyVectorStore


class HybridRetriever:

    def __init__(self):

        self.vector_store = PolicyVectorStore()

        self.chunks = []
        self.bm25 = None

    def load_bm25(self, chunks):

        self.chunks = chunks

        corpus = [
            chunk["text"].lower().split()
            for chunk in chunks
        ]

        self.bm25 = (
            BM25Okapi(corpus)
            if corpus else None
        )

    def retrieve(self, query, top_k=None):

        top_k = top_k or TOP_K

        # Semantic retrieval
        semantic_results = self.vector_store.search(
            query,
            top_k=top_k
        )

        # BM25 keyword retrieval
        keyword_results = []

        if self.bm25 is not None:

            tokens = query.lower().split()

            scores = self.bm25.get_scores(tokens)

            indices = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True
            )

            for index in indices[:top_k]:

                if scores[index] > 0:
                    keyword_results.append(
                        self.chunks[index]
                    )

        # Reciprocal Rank Fusion
        combined = {}

        for results in [
            semantic_results,
            keyword_results
        ]:

            for rank, item in enumerate(
                results,
                start=1
            ):

                key = item["id"]

                if key not in combined:

                    combined[key] = item.copy()
                    combined[key]["rrf_score"] = 0

                combined[key]["rrf_score"] += (
                    1 / (60 + rank)
                )

        return sorted(
            combined.values(),
            key=lambda x: x["rrf_score"],
            reverse=True
        )[:top_k]
