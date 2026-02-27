# -*- coding: utf-8 -*-
"""프로젝트 공통 설정. RAG_DATA, SFT_DATA, infer_rag_llm, eval 등에서 import 해서 사용 가능."""

import os

# --- 데이터 경로 ---
BASE_PATH = os.environ.get("BASE_PATH", "./medical_data")
SFT_OUTPUT = os.environ.get("SFT_OUTPUT", "medical_sft_train.jsonl")

# --- RAG (ChromaDB + 임베딩) ---
VECTOR_DB_PATH = os.environ.get("VECTOR_DB_PATH", "./medical_multilingual_db")
COLLECTION_NAME = "medical_knowledge"
EMBED_MODEL_NAME = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")
MAX_FILES = None  # 테스트 시 10000 등으로 제한, 전체는 None

# --- SFT 학습 ---
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "outputs")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "60"))  # 본 학습 시 500~1000 권장
BASE_LLM_NAME = "unsloth/llama-3-8b-instruct-bnb-4bit"

# --- 추론 ---
LLM_CHECKPOINT = os.environ.get("LLM_CHECKPOINT", "./outputs")  # outputs/final 우선 사용
TOP_K_RAG = int(os.environ.get("TOP_K_RAG", "5"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "512"))
# 채점(Evaluator) 속도 개선: 토큰·RAG 축소
TOP_K_EVALUATOR = int(os.environ.get("TOP_K_EVALUATOR", "3"))  # 채점 시 참고 문서 수 (적을수록 빠름)
EVALUATOR_MAX_TOKENS = int(os.environ.get("EVALUATOR_MAX_TOKENS", "220"))  # 판정+오답노트용
# 채점은 파인튜닝 LLM만 사용 (Gemini 채점 옵션 제거)

# --- Gemini (시나리오 생성) ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
