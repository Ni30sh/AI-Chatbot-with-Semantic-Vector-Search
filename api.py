from functools import lru_cache
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="SmartRAG API")


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)


class SourceReference(BaseModel):
    id: str
    source: str
    page: Any = None
    similarity: float | None = None


class AnswerResponse(BaseModel):
    answer: str
    sources: List[SourceReference]


@lru_cache(maxsize=1)
def get_rag_services():
    from rag_core import (
        EmbeddingManager,
        VectorStore,
        build_or_update_index,
        init_optional_llm,
    )

    embedding_manager = EmbeddingManager()
    vector_store = VectorStore()
    if vector_store.count() == 0:
        build_or_update_index(embedding_manager, vector_store)
    return embedding_manager, vector_store, init_optional_llm()


def retrieve(*args, **kwargs):
    from rag_core import retrieve as retrieve_from_store

    return retrieve_from_store(*args, **kwargs)


def generate_answer(*args, **kwargs):
    from rag_core import generate_answer as answer_from_context

    return answer_from_context(*args, **kwargs)


@app.post("/answer", response_model=AnswerResponse)
def answer_question(request: AnswerRequest):
    embedding_manager, vector_store, llm = get_rag_services()
    results = retrieve(vector_store, embedding_manager, request.question, top_k=request.top_k)
    if not results:
        return AnswerResponse(answer="No relevant context found.", sources=[])

    context = "\n\n".join(result["content"] for result in results)
    answer = generate_answer(llm, request.question, context)
    sources = []
    for result in results:
        metadata = result.get("metadata") or {}
        sources.append(
            SourceReference(
                id=result["id"],
                source=metadata.get("source_file") or metadata.get("source") or "unknown",
                page=metadata.get("page"),
                similarity=result.get("similarity"),
            )
        )
    return AnswerResponse(answer=answer, sources=sources)
