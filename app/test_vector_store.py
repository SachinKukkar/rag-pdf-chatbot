from ingest import load_pdf, chunk_text
from embeddings import EmbeddingModel
from vector_store import VectorStore

text = load_pdf("data/sample.pdf")
chunks = chunk_text(text)

embedder = EmbeddingModel()
embeddings = embedder.embed_texts(chunks)

store = VectorStore(embedding_dim=embeddings.shape[1])
store.add(embeddings, chunks)

query = "What is this document about?"
query_embedding = embedder.embed_query(query)

results = store.search(query_embedding)
print(results)
