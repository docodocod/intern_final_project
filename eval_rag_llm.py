# -*- coding: utf-8 -*-
"""
RAG+LLM 파이프라인 간단 평가.
medical_sft_train.jsonl에서 일부를 검증용으로 사용해 추론 후 키워드 겹침률로 품질 확인.
"""
import json
import os
import re
import sys

# 상위에서 infer 모듈 임포트
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_rag_llm import load_rag_components, load_llm, run_rag_llm

SFT_JSONL = os.environ.get("SFT_JSONL", "medical_sft_train.jsonl")
EVAL_SAMPLES = int(os.environ.get("EVAL_SAMPLES", "20"))  # 평가에 쓸 샘플 수
SKIP = int(os.environ.get("EVAL_SKIP", "1000"))  # 앞 1000건 건너뛰고 그다음부터 (데이터 분리 느낌)


def load_eval_data(path: str, n: int, skip: int):
    """jsonl에서 instruction/input/output 있는 행만 로드."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            if len(rows) >= n:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                inp = obj.get("input", "")
                out = obj.get("output", "")
                if inp and out:
                    # "상황: ..." 접두어 제거해 질문만 사용
                    q = inp.replace("상황:", "").strip() if inp.startswith("상황:") else inp
                    rows.append({"query": q, "expected": out})
            except json.JSONDecodeError:
                continue
    return rows


def tokenize_kr(text: str):
    """한국어 간단 토큰화: 공백+구두점 기준."""
    text = re.sub(r"\s+", " ", text).strip()
    return set(filter(None, re.split(r"[\s.,;:!?()]+", text)))


def keyword_overlap(pred: str, expected: str) -> float:
    """예측/정답 간 토큰 겹침 비율 (0~1). 정답 토큰 중 예측에 등장한 비율."""
    if not expected:
        return 1.0
    tok_e = tokenize_kr(expected)
    tok_p = tokenize_kr(pred)
    if not tok_e:
        return 1.0
    return len(tok_e & tok_p) / len(tok_e)


def run_eval():
    if not os.path.isfile(SFT_JSONL):
        print(f"파일 없음: {SFT_JSONL}")
        return
    data = load_eval_data(SFT_JSONL, n=EVAL_SAMPLES, skip=SKIP)
    if not data:
        print("평가 샘플 없음.")
        return
    print(f"평가 샘플 수: {len(data)} (skip={SKIP})")
    print("RAG/LLM 로드 중...")
    embed_model, collection = load_rag_components()
    model, tokenizer = load_llm()
    scores = []
    for i, item in enumerate(data):
        pred = run_rag_llm(
            item["query"],
            embed_model=embed_model,
            collection=collection,
            model=model,
            tokenizer=tokenizer,
        )
        score = keyword_overlap(pred, item["expected"])
        scores.append(score)
        if (i + 1) % 5 == 0:
            print(f"  [{i+1}/{len(data)}] 평균 키워드 겹침: {sum(scores)/len(scores):.3f}")
    avg = sum(scores) / len(scores)
    print("\n" + "=" * 40)
    print(f"평균 키워드 겹침률(정답 기준): {avg:.3f}")
    print("=" * 40)


if __name__ == "__main__":
    run_eval()
