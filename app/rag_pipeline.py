from app.embeddings import EmbeddingModel
from app.vector_store import VectorStore
from app.ingest import load_pdf, chunk_text


class RAGPipeline:
    def __init__(self, pdf_path: str):
        self.text = load_pdf(pdf_path)
        self.chunks = chunk_text(self.text)

        self.embedder = EmbeddingModel()
        embeddings = self.embedder.embed_texts(self.chunks)

        self.store = VectorStore(embedding_dim=embeddings.shape[1])
        self.store.add(embeddings, self.chunks)

    def answer(self, query: str) -> str:
        query_embedding = self.embedder.embed_query(query)
        relevant_chunks = self.store.search(query_embedding)

        context = "\n".join(relevant_chunks)
        response = f"Answer based on document context:\n\n{context}"

        return response


if __name__ == "__main__":
    rag = RAGPipeline("data/sample.pdf")
    print(rag.answer("What is this document about?"))
