
import os
import chromadb

from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_MODEL,
    CHROMA_DIR,
    COLLECTION
)


class PolicyVectorStore:

    def __init__(self):

        # Initialize persistent ChromaDB
        os.makedirs(CHROMA_DIR, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

        # Load or create collection
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine"}
        )

        # Load embedding model
        self.encoder = SentenceTransformer(
            EMBEDDING_MODEL
        )

    # Rebuild vector database
    def rebuild(self, chunks):

        try:
            self.client.delete_collection(
                name=COLLECTION
            )
        except Exception:
            pass

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine"}
        )

        if not chunks:
            print("No chunks available.")
            return

        texts = [chunk["text"] for chunk in chunks]

        ids = [str(chunk["id"]) for chunk in chunks]

        metadatas = [
            {
                "source": str(chunk["source"]),
                "chunk_index": int(chunk.get("chunk_index", 0))
            }
            for chunk in chunks
        ]

        embeddings = self.encoder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        ).tolist()

        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings
        )

        print(
            f"Successfully stored {len(texts)} chunks in ChromaDB."
        )

    # Semantic search
    def search(self, query, top_k=6):

        if not query or not query.strip():
            return []

        count = self.collection.count()

        if count == 0:
            print("ChromaDB collection is empty.")
            return []

        query_embedding = self.encoder.encode(
            [query],
            normalize_embeddings=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, count),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        rows = []

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for index, document in enumerate(documents):

            metadata = metadatas[index] or {}

            rows.append({
                "id": ids[index],
                "text": document,
                "source": metadata.get("source", "Unknown"),
                "chunk_index": metadata.get("chunk_index", 0),
                "score": float(distances[index])
            })

        return rows
