# -*- coding: utf-8 -*-
"""
Gemini LLM으로 임상 시뮬레이션 시나리오 생성.
환경변수 GEMINI_API_KEY 필요. (또는 config에서 GEMINI_API_KEY)
google-genai 패키지 사용 (구 google-generativeai 대체).
"""
import json
import os
import re
from typing import List

try:
    from google import genai
    _HAS_GENAI = True
except ImportError:
    _HAS_GENAI = False

try:
    from config import GEMINI_API_KEY
except ImportError:
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

DEFAULT_MODEL = "gemini-2.0-flash"


def _get_client():
    if not _HAS_GENAI:
        raise RuntimeError("google-genai 패키지가 필요합니다: pip install google-genai")
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY가 설정되지 않았습니다. 환경변수 또는 config.py에 설정하세요.")
    return genai.Client(api_key=GEMINI_API_KEY)


def generate_single_situation(topic: str) -> str:
    """
    주제에 맞는 환자 상황을 **한 편의 글로** 생성 (단계/번호 없음).
    진단·처방은 포함하지 않고, 주소·병력·증상·진찰 소견만 서술.
    """
    client = _get_client()
    prompt = f"""당신은 의료 교육용 임상 시뮬레이션을 작성하는 전문가입니다.
다음 주제에 맞는 **환자 상황**을 한 편의 글로 작성해주세요.

주제: {topic}

요구사항:
- 번호([1],[2])나 단계 구분 없이, 자연스러운 문단으로 이어지는 **한 편의 환자 상황 설명**으로 써주세요.
- 포함할 내용: 환자가 진료실에 온 상황, 주소(主訴), 병력, 증상, 이학적 검사/진찰 소견 등.
- **진단, 처방, 치료 계획은 쓰지 마세요.** 수험자가 스스로 판단하도록 상황만 제시합니다.
- 3~6문단 정도의 분량으로 작성하세요.

환자 상황만 출력하세요 (다른 설명 없이):"""

    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=prompt,
    )
    raw = (getattr(response, "text", None) or "").strip()
    return raw


def _extract_json_block(text: str) -> str:
    """마크다운 코드블록 또는 그냥 [...] 중 JSON 배열 부분 추출."""
    text = (text or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        return m.group(1).strip()
    start = text.find("[")
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "[":
                depth += 1
            elif text[i] == "]":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return text


def generate_scenarios(topic: str, num_steps: int = 4) -> List[dict]:
    """
    Gemini로 주제에 맞는 단계별 임상 시나리오 생성.
    Returns: [ {"id": 1, "text": "환자 상황...", "next_id": 2}, ... ]
    """
    client = _get_client()
    prompt = f"""당신은 의료 교육용 임상 시뮬레이션 시나리오를 작성하는 전문가입니다.
다음 주제에 맞는 **{num_steps}단계** 상호작용형 시나리오를 만들어주세요.

주제: {topic}

요구사항:
- 각 단계는 한 번에 하나의 환자 상황만 제시합니다.
- 수험자는 "이 단계에서 무엇을 물어보고, 무엇을 확인해야 하는지"를 직접 작성합니다.
- 마지막 단계는 처방/진단/퇴실 교육 등 결론으로 끝나도록 합니다.
- 반드시 **JSON 배열**만 출력하세요. 다른 설명은 넣지 마세요.

JSON 형식 (한글 키 사용):
[
  {{ "id": 1, "text": "1단계 환자 상황 설명 (한 문단)", "next_id": 2 }},
  {{ "id": 2, "text": "2단계 환자 상황", "next_id": 3 }},
  ...
  {{ "id": {num_steps}, "text": "마지막 단계", "next_id": null }}
]

JSON 배열만 출력하세요:"""

    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=prompt,
    )
    raw = (getattr(response, "text", None) or "").strip()
    json_str = _extract_json_block(raw)
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError:
        raise ValueError(f"Gemini 응답에서 JSON을 파싱할 수 없습니다. raw:\n{raw[:500]}")

    if not isinstance(data, list):
        data = [data]
    result = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        nid = item.get("next_id")
        if nid is None and i < len(data) - 1:
            nid = (i + 2)
        elif i == len(data) - 1:
            nid = None
        else:
            nid = nid if nid is not None else (i + 2)
        result.append({
            "id": item.get("id", i + 1),
            "text": item.get("text", str(item)).strip(),
            "next_id": nid,
        })
    return result
