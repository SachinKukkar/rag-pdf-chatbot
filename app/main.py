from fastapi import FastAPI
from pydantic import BaseModel
from app.rag_pipeline import RAGPipeline

app = FastAPI(title="Mini RAG API")

rag = RAGPipeline("data/sample.pdf")


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str


@app.post("/ask", response_model=QueryResponse)
def ask_question(request: QueryRequest):
    answer = rag.answer(request.question)
    return {"answer": answer}
