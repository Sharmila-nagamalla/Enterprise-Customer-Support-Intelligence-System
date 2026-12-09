
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.rag.pipeline import CustomerSupportRAG

app = FastAPI(
    title="Enterprise Customer Support Intelligence System",
    description="AI-powered customer support using RAG and LLMs",
    version="1.0.0"
)

rag_pipeline = None


class QuestionRequest(BaseModel):
    question: str
    few_shot: bool = False


@app.on_event("startup")
def startup_event():
    global rag_pipeline
    rag_pipeline = CustomerSupportRAG()


@app.get("/")
def home():
    return {
        "message": "Enterprise Customer Support Intelligence API is running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/ask")
def ask_question(request: QuestionRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        result = rag_pipeline.ask(
            request.question,
            few_shot=request.few_shot
        )
        return result

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
