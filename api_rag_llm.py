# -*- coding: utf-8 -*-
"""
infer_rag_llm을 FastAPI로 노출.
- POST /query: RAG + 파인튜닝 LLM 질의/응답
- POST /evaluate: 지식 기반 채점 (시나리오 + 수험자 답변 → PASS/FAIL, 오답노트)
"""
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# RTX 5080: 모델 로드 전 xformers 비활성화
import unsloth.utils.attention_dispatch as _attn_dispatch
import unsloth.models.llama as _llama
_attn_dispatch.HAS_XFORMERS = False
_llama.HAS_XFORMERS = False

from infer_rag_llm import (
    load_rag_components,
    load_llm,
    run_rag_llm,
    evaluate_answer,
    TOP_K_RAG,
    MAX_NEW_TOKENS,
)


# --- 요청/응답 스키마 ---

class QueryRequest(BaseModel):
    """RAG + LLM 질의 요청."""
    question: str = Field(..., description="의학적 질문")
    top_k: Optional[int] = Field(None, description="RAG 검색 개수 (기본값 사용 시 생략)")
    max_new_tokens: Optional[int] = Field(None, description="생성 최대 토큰 수 (기본값 사용 시 생략)")


class QueryResponse(BaseModel):
    """RAG + LLM 질의 응답."""
    answer: str = Field(..., description="모델이 생성한 답변")


class EvaluateRequest(BaseModel):
    """지식 기반 채점 요청."""
    scenario: str = Field(..., description="환자/상황 시나리오")
    user_answer: str = Field(..., description="수험자 답변")
    top_k: Optional[int] = Field(None, description="RAG 검색 개수 (기본값 사용 시 생략)")


class EvaluateResponse(BaseModel):
    """지식 기반 채점 응답."""
    pass_: bool = Field(..., alias="pass", description="PASS 여부")
    feedback: str = Field("", description="오답노트 (FAIL 시)")
    next_scenario_trigger: bool = Field(..., description="다음 시나리오 진행 가능 여부")
    raw_response: str = Field("", description="채점 LLM 원문 (디버깅용)")

    class Config:
        populate_by_name = True


# --- 앱 생명주기: 시작 시 RAG/LLM 로드 ---

_embed_model = None
_collection = None
_model = None
_tokenizer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _embed_model, _collection, _model, _tokenizer
    try:
        _embed_model, _collection = load_rag_components()
        _model, _tokenizer = load_llm()
        yield
    finally:
        _embed_model = _collection = _model = _tokenizer = None


app = FastAPI(
    title="RAG + 파인튜닝 LLM API",
    description="의료 지식 RAG 검색 및 파인튜닝 LLaMA 기반 질의/채점",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_components():
    if _model is None or _tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="모델이 아직 로드되지 않았습니다. 서버 시작 후 잠시 후 다시 시도하세요.",
        )
    return _embed_model, _collection, _model, _tokenizer


# --- 엔드포인트 ---

@app.get("/health")
async def health():
    """서버 및 모델 로드 상태 확인."""
    ready = _model is not None and _tokenizer is not None
    return {"status": "ok" if ready else "loading", "model_loaded": ready}


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """
    질문을 받아 RAG 검색 후 파인튜닝 LLM으로 답변 생성.
    """
    embed_model, collection, model, tokenizer = _get_components()
    top_k = req.top_k if req.top_k is not None else TOP_K_RAG
    max_tokens = req.max_new_tokens if req.max_new_tokens is not None else MAX_NEW_TOKENS
    try:
        answer = run_rag_llm(
            req.question,
            embed_model=embed_model,
            collection=collection,
            model=model,
            tokenizer=tokenizer,
            top_k=top_k,
            max_new_tokens=max_tokens,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"추론 오류: {str(e)}")
    return QueryResponse(answer=answer)


@app.post("/evaluate", response_model=EvaluateResponse)
async def evaluate(req: EvaluateRequest):
    """
    시나리오와 수험자 답변으로 지식 기반 채점 (PASS/FAIL, 오답노트).
    """
    embed_model, collection, model, tokenizer = _get_components()
    top_k = req.top_k if req.top_k is not None else TOP_K_RAG
    try:
        result = evaluate_answer(
            req.scenario,
            req.user_answer,
            embed_model=embed_model,
            collection=collection,
            model=model,
            tokenizer=tokenizer,
            top_k=top_k,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"채점 오류: {str(e)}")
    return EvaluateResponse(
        pass_=result["pass"],
        feedback=result.get("feedback", ""),
        next_scenario_trigger=result.get("next_scenario_trigger", result["pass"]),
        raw_response=result.get("raw_response", ""),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api_rag_llm:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )
