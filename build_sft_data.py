# -*- coding: utf-8 -*-
"""
파인튜닝(SFT)용 데이터만 생성.
medical_data/TL_* 폴더의 JSON(question, answer) → medical_sft_train.jsonl
RAG/임베딩 없음.
"""
import json
import os
import re

# --- 설정 ---
BASE_PATH = os.environ.get("BASE_PATH", "./medical_data")
SFT_OUTPUT = os.environ.get("SFT_OUTPUT", "medical_sft_train.jsonl")
MAX_FILES = None  # 테스트용 제한 (None이면 전체)


def clean_mcq_data(text, is_answer=False):
    """객관식 문제 노이즈 제거."""
    if not text:
        return ""
    if is_answer:
        return re.sub(r'^\d\)\s*', '', text).strip()
    cleaned = re.sub(
        r'다음 중\s+|다음\s+설명\s+중\s+|에\s+대한\s+설명으로\s+(옳은|적절한|틀린|옳지 않은)\s+것은\??',
        '', text
    )
    cleaned = re.split(r'(?:^|\n)\s*\d\)\s', cleaned)[0].strip()
    return cleaned


def build_sft_data():
    files_to_process = [
        (root, f)
        for root, _, files in os.walk(BASE_PATH)
        for f in files
        if f.endswith(".json") and "TL_" in root
    ]
    if MAX_FILES is not None:
        files_to_process = files_to_process[:MAX_FILES]
    sft_dataset = []
    for i, (root, file_name) in enumerate(files_to_process):
        file_path = os.path.join(root, file_name)
        try:
            with open(file_path, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
        except Exception as e:
            print(f"❌ 오류 ({file_path}): {e}")
            continue
        raw_q = data.get("question", "")
        raw_a = data.get("answer", "")
        refined_q = clean_mcq_data(raw_q, is_answer=False)
        refined_a = clean_mcq_data(raw_a, is_answer=True)
        sft_dataset.append({
            "instruction": "의학적 상황에 대해 전문적인 소견을 답변하세요.",
            "input": f"상황: {refined_q}",
            "output": refined_a,
        })
        if (i + 1) % 500 == 0:
            print(f"⏳ SFT 데이터 처리 중... {i+1}/{len(files_to_process)}")
    with open(SFT_OUTPUT, "w", encoding="utf-8") as f:
        for entry in sft_dataset:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"✅ SFT 데이터셋 저장: {len(sft_dataset)}건 → {SFT_OUTPUT}")


if __name__ == "__main__":
    build_sft_data()
