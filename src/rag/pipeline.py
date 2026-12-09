
from src.config import (
    KB,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

from src.rag.document_loader import (
    load_markdown_documents
)

from src.rag.chunking import make_chunks

from src.rag.retrieval import HybridRetriever

from src.llm.generator import Generator


class CustomerSupportRAG:

    def __init__(self):

        # Load knowledge-base documents
        documents = load_markdown_documents(KB)

        # Split documents into chunks
        chunks = make_chunks(
            documents,
            CHUNK_SIZE,
            CHUNK_OVERLAP
        )

        # Initialize hybrid retrieval
        self.retriever = HybridRetriever()

        self.retriever.load_bm25(chunks)

        # Initialize LLM generator
        self.generator = Generator()

    def ask(self, question, few_shot=False):

        # Retrieve relevant documents
        retrieved = self.retriever.retrieve(question)

        # Generate answer
        answer = self.generator.answer(
            question,
            retrieved,
            few_shot
        )

        # Add retrieved document information
        answer["retrieved_context"] = [
            {
                "source": item["source"],
                "chunk_index": item.get("chunk_index"),
                "text": item["text"]
            }
            for item in retrieved
        ]

        return answer
