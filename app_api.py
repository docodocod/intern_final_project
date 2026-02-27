# -*- coding: utf-8 -*-
"""
FastAPI: RAG+파인튜닝 LLM 질의/응답 + 임상 시뮬레이션(전체 상황 한 번에).
- POST/GET /query: 질문 → RAG+LLM 답변
- POST /session/start: 세션 시작 → 전체 상황(시나리오 전체) 한 번에 반환
- GET /session/{session_id}/scenario: 전체 상황 재조회
- POST /session/{session_id}/answer: 사용자 답 제출 → 한 번에 채점(PASS/FAIL + 피드백)
- POST /scenario/generate: Gemini로 시나리오 생성 (GEMINI_API_KEY 필요)
- GET /scenario/list: 현재 시나리오 목록(미리보기)
실행: uvicorn app_api:app --reload --host 0.0.0.0
"""
import os
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# 앱 생성 시점에 모델/DB 로드하지 않고, 첫 요청 시 로드(지연 로드)
_embed_model = None
_collection = None
_llm_model = None
_tokenizer = None

# 시나리오 데이터 캐시
_scenario_data = None
# 세션: session_id -> { "full_situation": str }  (전체 상황 한 번에 제공)
_sessions = {}
# 채점 결과 캐시 (동일 시나리오+답이면 재사용, 속도 개선)
_eval_cache = {}
_EVAL_CACHE_MAX = 200


def get_models():
    global _embed_model, _collection, _llm_model, _tokenizer
    if _llm_model is None:
        from infer_rag_llm import load_rag_components, load_llm
        _embed_model, _collection = load_rag_components()
        _llm_model, _tokenizer = load_llm()
    return _embed_model, _collection, _llm_model, _tokenizer


def get_scenario_data():
    global _scenario_data
    if _scenario_data is None:
        from scenario_loader import load_scenarios
        _scenario_data = load_scenarios()
    return _scenario_data


def get_scenarios_list():
    data = get_scenario_data()
    return data.get("scenarios") or []


app = FastAPI(
    title="의료 RAG+LLM & 임상 시뮬레이션 API",
    description="질문 답변, 시나리오 진행 및 사용자 답 검증(RAG+LLM), Gemini 시나리오 생성",
    version="1.0.0",
)


# --- 요청/응답 스키마 ---

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    max_new_tokens: int = 512


class QueryResponse(BaseModel):
    query: str
    answer: str


class AnswerSubmitRequest(BaseModel):
    user_answer: str = Field(..., description="수험자가 작성한 답 (무엇을 물어보고 확인할지)")


class ScenarioGenerateRequest(BaseModel):
    topic: str = Field(..., description="시나리오 주제 (예: 메스꺼움과 식은땀, 요통 환자)")
    num_steps: int = Field(4, ge=2, le=10, description="시나리오 단계 수 (single_narrative=True면 무시)")
    single_narrative: bool = Field(False, description="True면 단계 없이 환자 상황 한 편만 생성")


# --- Health & Query (기존) ---

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    try:
        embed_model, collection, model, tokenizer = get_models()
        from infer_rag_llm import run_rag_llm
        answer = run_rag_llm(
            req.query,
            embed_model=embed_model,
            collection=collection,
            model=model,
            tokenizer=tokenizer,
            top_k=req.top_k,
            max_new_tokens=req.max_new_tokens,
        )
        return QueryResponse(query=req.query, answer=answer)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/query")
def query_get(q: str = "", top_k: int = 5, max_new_tokens: int = 512):
    if not q.strip():
        raise HTTPException(status_code=400, detail="q 파라미터 필요")
    try:
        embed_model, collection, model, tokenizer = get_models()
        from infer_rag_llm import run_rag_llm
        answer = run_rag_llm(
            q,
            embed_model=embed_model,
            collection=collection,
            model=model,
            tokenizer=tokenizer,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
        )
        return {"query": q, "answer": answer}
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- 전체 상황 한 번에 제공 + 한 번 채점 ---

@app.post("/session/start")
def session_start():
    """
    새 시뮬레이션 세션을 시작하고 **전체 상황**(시나리오 전체)을 한 번에 반환합니다.
    반환된 session_id로 GET /session/{session_id}/scenario 로 전체 상황 재조회,
    POST /session/{session_id}/answer 로 답 제출 후 한 번에 채점받을 수 있습니다.
    매번 scenarios.json을 다시 읽어서, 방금 저장한 시나리오가 바로 반영됩니다.
    """
    from scenario_loader import load_scenarios, get_full_situation
    data = load_scenarios()
    scenarios = data.get("scenarios") or []
    if not scenarios:
        raise HTTPException(status_code=503, detail="시나리오가 없습니다. scenarios.json을 확인하거나 /scenario/generate로 생성하세요.")
    full_situation = get_full_situation(scenarios)
    if not full_situation.strip():
        raise HTTPException(status_code=503, detail="전체 상황을 만들 수 없습니다.")
    session_id = str(uuid.uuid4())
    _sessions[session_id] = {"full_situation": full_situation}
    return {
        "session_id": session_id,
        "full_situation": full_situation,
        "message": "전체 상황입니다. 무엇을 물어보고 확인하고 처방할지 서술한 뒤 /session/{session_id}/answer 로 제출하세요.",
    }


@app.get("/session/{session_id}/scenario")
def get_current_scenario(session_id: str):
    """이 세션의 전체 상황을 다시 반환합니다."""
    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다. /session/start 로 시작하세요.")
    full_situation = _sessions[session_id].get("full_situation", "")
    return {"full_situation": full_situation, "message": "전체 상황입니다. 답을 제출하려면 POST /session/{session_id}/answer 를 사용하세요."}


@app.post("/session/{session_id}/answer")
def submit_answer(session_id: str, req: AnswerSubmitRequest):
    """
    전체 상황에 대한 사용자 답을 제출하면 RAG+파인튜닝 LLM으로 한 번에 적절성 검증합니다.
    PASS/FAIL과 피드백(오답노트)만 반환합니다. (다음 시나리오 없음)
    """
    from infer_rag_llm import evaluate_answer

    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다.")
    full_situation = _sessions[session_id].get("full_situation", "")
    if not full_situation:
        raise HTTPException(status_code=400, detail="이 세션에 전체 상황이 없습니다.")

    cache_key = (hash(full_situation), hash(req.user_answer))
    if cache_key in _eval_cache:
        result = _eval_cache[cache_key]
    else:
        embed_model, collection, model, tokenizer = get_models()
        result = evaluate_answer(
            full_situation,
            req.user_answer,
            embed_model=embed_model,
            collection=collection,
            model=model,
            tokenizer=tokenizer,
        )
        _eval_cache[cache_key] = result
        if len(_eval_cache) > _EVAL_CACHE_MAX:
            first_key = next(iter(_eval_cache))
            del _eval_cache[first_key]

    if result["pass"]:
        return {
            "passed": True,
            "feedback": None,
            "message": "적절합니다.",
        }
    return {
        "passed": False,
        "feedback": result.get("feedback", ""),
        "message": "답변이 부족하거나 부적절합니다. 오답노트를 참고해 다시 시도하세요.",
    }


# --- Gemini 시나리오 생성 ---

@app.post("/scenario/generate")
def scenario_generate(req: ScenarioGenerateRequest):
    """
    Gemini LLM으로 주제에 맞는 시나리오를 생성합니다.
    single_narrative=True면 단계 없이 환자 상황 한 편만 생성, False면 단계별 시나리오 생성.
    반환된 시나리오를 저장하려면 POST /scenario/save 를 사용하세요.
    """
    try:
        if req.single_narrative:
            from gemini_scenario import generate_single_situation
            full_situation = generate_single_situation(req.topic)
            scenarios = [{"id": 1, "text": full_situation, "next_id": None}]
            return {
                "topic": req.topic,
                "single_narrative": True,
                "full_situation": full_situation,
                "scenarios": scenarios,
                "message": "환자 상황 한 편 생성 완료. POST /scenario/save 로 저장하세요.",
            }
        from gemini_scenario import generate_scenarios
        scenarios = generate_scenarios(req.topic, num_steps=req.num_steps)
        return {
            "topic": req.topic,
            "num_steps": req.num_steps,
            "scenarios": scenarios,
            "message": "생성 완료. POST /scenario/save 로 현재 시나리오를 이 목록으로 교체할 수 있습니다.",
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


class ScenarioSaveRequest(BaseModel):
    title: str = Field("Generated", description="시나리오 세트 제목")
    scenarios: list = Field(..., description="scenario/generate 에서 반환된 scenarios 배열")


@app.post("/scenario/save")
def scenario_save(req: ScenarioSaveRequest):
    """generate로 만든 시나리오 목록을 scenarios.json에 저장합니다. 기존 시나리오를 대체합니다."""
    from scenario_loader import save_scenarios
    data = {
        "title": req.title,
        "description": "Gemini로 생성된 시나리오. 시나리오 id 순서대로 진행.",
        "scenarios": req.scenarios,
    }
    save_scenarios(data)
    global _scenario_data
    _scenario_data = data
    return {"saved": True, "count": len(req.scenarios), "message": "scenarios.json이 업데이트되었습니다."}


@app.get("/scenario/list")
def scenario_list():
    """현재 로드된 시나리오 목록(미리보기)을 반환합니다."""
    data = get_scenario_data()
    scenarios = data.get("scenarios") or []
    return {"title": data.get("title"), "count": len(scenarios), "scenarios": scenarios}
