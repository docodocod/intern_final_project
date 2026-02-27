# -*- coding: utf-8 -*-
"""
RAG + 파인튜닝 LLM 추론 스크립트.
질문 → ChromaDB(BGE-M3) 검색 → 참고문서 + 질문으로 파인튜닝 모델 답변 생성.
"""
import os
import sys

# RTX 5080: xformers 비활성화 (모델 로드 전에 적용)
import unsloth.utils.attention_dispatch as _attn_dispatch
import unsloth.models.llama as _llama
_attn_dispatch.HAS_XFORMERS = False
_llama.HAS_XFORMERS = False

from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer
from unsloth import FastLanguageModel
import torch

# --- 설정 (config.py 있으면 해당 값 사용) ---
try:
    from config import (
        VECTOR_DB_PATH,
        COLLECTION_NAME,
        EMBED_MODEL_NAME,
        LLM_CHECKPOINT,
        MAX_NEW_TOKENS,
        TOP_K_RAG,
        TOP_K_EVALUATOR,
        EVALUATOR_MAX_TOKENS,
    )
except ImportError:
    VECTOR_DB_PATH = os.environ.get("VECTOR_DB_PATH", "./medical_multilingual_db")
    COLLECTION_NAME = "medical_knowledge"
    EMBED_MODEL_NAME = "BAAI/bge-m3"
    LLM_CHECKPOINT = os.environ.get("LLM_CHECKPOINT", "./outputs")
    MAX_NEW_TOKENS = 512
    TOP_K_RAG = 5
    TOP_K_EVALUATOR = 3
    EVALUATOR_MAX_TOKENS = 220


def load_rag_components():
    """ChromaDB + 임베딩 모델 로드."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = SentenceTransformer(EMBED_MODEL_NAME, device=device)
    client = PersistentClient(path=VECTOR_DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    return embed_model, collection


def _resolve_checkpoint(path: str) -> str:
    """outputs/ 일 때 outputs/final 우선, 없으면 checkpoint-* 중 최신 경로 반환."""
    if not os.path.isdir(path):
        return path
    final_dir = os.path.join(path, "final")
    if os.path.isdir(final_dir):
        return final_dir
    import glob
    checkpoints = glob.glob(os.path.join(path, "checkpoint-*"))
    if not checkpoints:
        return path
    def step(p):
        try:
            return int(os.path.basename(p).replace("checkpoint-", ""))
        except ValueError:
            return 0
    return max(checkpoints, key=step)


def load_llm():
    """파인튜닝된 LLM 로드 (outputs/ = 어댑터만 저장된 경우 기본 모델 + 어댑터)."""
    ckpt = _resolve_checkpoint(LLM_CHECKPOINT)
    if not os.path.isdir(ckpt):
        raise FileNotFoundError(
            f"모델 경로가 없습니다: {LLM_CHECKPOINT}. SFT_DATA.py로 먼저 학습하세요."
        )
    # 체크포인트에 adapter만 있는지 확인 (config.json 없고 adapter_config.json 있음)
    has_full_config = os.path.isfile(os.path.join(ckpt, "config.json"))

    if has_full_config:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=ckpt,
            max_seq_length=2048,
            load_in_4bit=True,
        )
    else:
        # 어댑터만 저장된 경우: 기본 모델 로드 후 어댑터 로드
        base_name = "unsloth/llama-3-8b-instruct-bnb-4bit"
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_name,
            max_seq_length=2048,
            load_in_4bit=True,
        )
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ckpt)
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def retrieve(embed_model, collection, query: str, top_k: int = TOP_K_RAG):
    """질문으로 ChromaDB에서 관련 문서 검색."""
    emb = embed_model.encode(query).tolist()
    result = collection.query(
        query_embeddings=[emb],
        n_results=top_k,
        include=["documents", "metadatas"],
    )
    docs = result["documents"][0] if result["documents"] else []
    return docs


def build_prompt(query: str, documents: list) -> str:
    """참고문서 + 질문으로 프롬프트 구성 (학습 포맷과 유사)."""
    instruction = "아래 참고 문헌을 바탕으로 의학적 질문에 전문적으로 답하세요."
    ref_text = "\n\n".join([f"[{i+1}] {d}" for i, d in enumerate(documents) if d])
    if not ref_text:
        ref_text = "(참고 문헌 없음)"
    input_text = f"참고 문헌:\n{ref_text}\n\n질문: {query}"
    return f"### 지시: {instruction}\n### 입력: {input_text}\n### 응답:"


def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS):
    """모델로 답변 생성. repetition_penalty로 반복 붕괴(절절절...) 방지."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            repetition_penalty=1.2,
            no_repeat_ngram_size=4,
        )
    # 입력 부분 제외하고 디코딩
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    reply = reply.strip()
    # 반복 붕괴(절절절 등) 시 짧게 자르고 안내
    if len(reply) > 30 and _is_repetitive(reply):
        reply = reply[:50].strip() + " [반복으로 인해 생략됨]"
    return reply


def _is_repetitive(text: str, min_len: int = 30) -> bool:
    """같은 짧은 패턴(1~4글자)이 반복되면 True."""
    text = text.strip()
    if len(text) < min_len:
        return False
    for n in (1, 2, 3, 4):
        if n * 10 > len(text):
            break
        pattern = text[:n]
        rep = (len(text) // n) * n
        if rep >= 10 and pattern * (len(text) // n) == text[:rep]:
            return True
    return False


def run_rag_llm(
    query: str,
    embed_model=None,
    collection=None,
    model=None,
    tokenizer=None,
    top_k: int = TOP_K_RAG,
    max_new_tokens: int = MAX_NEW_TOKENS,
):
    """
    한 번의 질문에 대해 RAG 검색 후 LLM 답변 반환.
    embed_model, collection, model, tokenizer를 None으로 두면 내부에서 로드(캐시 권장).
    """
    if embed_model is None or collection is None:
        embed_model, collection = load_rag_components()
    if model is None or tokenizer is None:
        model, tokenizer = load_llm()

    docs = retrieve(embed_model, collection, query, top_k=top_k)
    prompt = build_prompt(query, docs)
    answer = generate_answer(model, tokenizer, prompt, max_new_tokens=max_new_tokens)
    return answer


# --- 지식 기반 채점 (Evaluator) ---


def build_evaluator_prompt(scenario: str, user_answer: str, documents: list) -> str:
    """
    RAG로 검색된 Chunk와 사용자 답변을 대조해, 의학적으로 타당한지 판단하도록 하는 프롬프트.
    PASS 시 다음 단계 트리거, FAIL 시 오답 노트 생성 지시.
    """
    ref_text = "\n\n".join([f"[{i+1}] {d}" for i, d in enumerate(documents) if d])
    if not ref_text:
        ref_text = "(참고 문헌 없음)"
    instruction = (
        "당신은 의료 교육 채점자입니다. 아래 [참고 지식]과 [환자 시나리오]를 기준으로 "
        "[수험자 답변]이 의학적으로 타당한지 판단하세요. "
        "병력 청취·진찰·검사·처방 등 의료적 대응이 전혀 없거나, '집에 가세요'처럼 퇴거만 권유하는 등 부적절한 답변은 반드시 FAIL로 판정하세요. "
        "반드시 다음 형식으로만 답하세요.\n"
        "판정: PASS 또는 판정: FAIL\n"
        "오답노트: (FAIL인 경우에만, 참고 지식에 근거한 구체적인 피드백을 2~4문장으로 작성. PASS면 비워두거나 '해당없음')"
    )
    input_text = (
        f"[참고 지식]\n{ref_text}\n\n"
        f"[환자 시나리오]\n{scenario}\n\n"
        f"[수험자 답변]\n{user_answer}"
    )
    return f"### 지시: {instruction}\n### 입력: {input_text}\n### 응답:"


def parse_evaluator_response(response: str) -> dict:
    """
    채점 LLM 응답에서 판정(PASS/FAIL)과 오답노트 추출.
    명시적으로 '판정: PASS'가 있을 때만 PASS, 그 외에는 FAIL(보수적 채점).
    """
    response = (response or "").strip()
    upper = response.upper()
    passed = False
    if "판정: FAIL" in response or "판정:FAIL" in upper or "FAIL" in upper[:150]:
        passed = False
    elif "판정: PASS" in response or "판정:PASS" in upper:
        passed = True
    feedback = ""
    if "오답노트:" in response:
        try:
            feedback = response.split("오답노트:")[-1].split("판정:")[0].strip()
        except Exception:
            feedback = response
    if not feedback and not passed:
        feedback = response
    return {
        "pass": passed,
        "feedback": feedback[:1500] if feedback else "",
        "next_scenario_trigger": passed,
    }


def evaluate_answer(
    scenario: str,
    user_answer: str,
    embed_model=None,
    collection=None,
    model=None,
    tokenizer=None,
    top_k: int = None,
) -> dict:
    """
    지식 기반 채점 (Evaluator). 파인튜닝 LLM만 사용.
    RAG로 검색된 전문 지식과 사용자 답변을 대조해 PASS/FAIL을 결정하고,
    FAIL 시 참고 지식 기반 오답 노트를 생성합니다.
    """
    if top_k is None:
        top_k = TOP_K_EVALUATOR
    if embed_model is None or collection is None:
        embed_model, collection = load_rag_components()
    if model is None or tokenizer is None:
        model, tokenizer = load_llm()
    query = f"{scenario}\n{user_answer}"
    docs = retrieve(embed_model, collection, query, top_k=top_k)
    prompt = build_evaluator_prompt(scenario, user_answer, docs)
    raw = generate_answer(
        model, tokenizer, prompt, max_new_tokens=EVALUATOR_MAX_TOKENS
    )
    result = parse_evaluator_response(raw)
    result["raw_response"] = raw
    return result


def main():
    args = sys.argv[1:]
    # 채점 모드: --evaluate "시나리오" "사용자 답변"
    if len(args) >= 3 and args[0] == "--evaluate":
        scenario = args[1]
        user_answer = args[2]
        print("시나리오:", scenario[:80], "...")
        print("사용자 답변:", user_answer[:80], "...")
        print("\n채점 중 (RAG + 지식 기반)...")
        result = evaluate_answer(scenario, user_answer)
        print("\n판정:", "PASS" if result["pass"] else "FAIL")
        print("다음 시나리오 진행:", result["next_scenario_trigger"])
        if result["feedback"]:
            print("오답노트:", result["feedback"])
        return

    # 기본: 질문 → 답변 생성
    if args:
        question = " ".join(args)
    else:
        question = "퇴행성 관절염의 비수술적 치료 방법은 무엇인가요?"
    print("질문:", question)
    print("검색 및 생성 중...")
    answer = run_rag_llm(question)
    print("\n답변:", answer)


if __name__ == "__main__":
    main()
