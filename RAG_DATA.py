# -*- coding: utf-8 -*-
"""
RAG 구축 + SFT 데이터 생성을 순서대로 실행.
- 개별 실행: build_sft_data.py (SFT용 jsonl만), build_rag.py (RAG 벡터 DB만)
- 한 번에 실행: python RAG_DATA.py
"""
from build_sft_data import build_sft_data
from build_rag import build_rag


def build_total_system():
    print("=== 1/2 SFT용 데이터 생성 (TL_ → jsonl) ===")
    build_sft_data()
    print("\n=== 2/2 RAG 벡터 DB 구축 (TS_ → ChromaDB) ===")
    build_rag()
    print("\n✨ 전체 완료.")


if __name__ == "__main__":
    build_total_system()
