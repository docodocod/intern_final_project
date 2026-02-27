# 의료 RAG + SFT 파이프라인

의료 지식 데이터로 RAG(벡터 DB) 구축과 LLaMA-3-8B 파인튜닝 후, 질문에 대한 답변을 생성하는 파이프라인입니다.

## 1. 환경 준비

- Python 3.10+
- CUDA (권장): RTX 5080 등은 cu128 휠 사용  
  `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128`
- 기타: `pip install sentence-transformers chromadb unsloth trl transformers datasets peft`

## 2. 실행 순서

### Step 1: 데이터 준비

`medical_data/` 아래에 다음 구조로 JSON 파일을 두세요.

- **TL_*** 폴더: 학습용 Q&A (필드: `question`, `answer`)
- **TS_*** 폴더: 지식 문서 (필드: `content`, `c_id`, `source_spec` 등)

### Step 2: RAG + SFT 데이터 생성

```bash
python RAG_DATA.py
```

- `medical_sft_train.jsonl` 생성 (SFT용)
- `medical_multilingual_db/` 에 ChromaDB 구축 (BGE-M3 임베딩)
- 테스트 시 `RAG_DATA.py` 내 `MAX_FILES = 10000` 등으로 제한 가능

### Step 3: SFT 학습

```bash
python SFT_DATA.py
```

- `medical_sft_train.jsonl` 로 LLaMA-3-8B LoRA 파인튜닝
- 결과: `outputs/` (체크포인트), `outputs/final` (최종 저장)

### Step 4: 추론 (RAG + 파인튜닝 모델)

```bash
python infer_rag_llm.py "퇴행성 관절염의 비수술적 치료 방법은?"
```

- 인자 없이 실행하면 기본 질문으로 동작
- 질문 → ChromaDB 검색 → 참고문서 + 질문으로 모델 답변 생성

### Step 5: 간단 평가 (선택)

```bash
python eval_rag_llm.py
```

- `medical_sft_train.jsonl` 에서 일부 샘플로 추론 후 키워드 겹침률 출력  
- `EVAL_SAMPLES=20 EVAL_SKIP=1000` 등 환경 변수로 조정 가능

## 3. 설정

- **config.py**: 경로·모델명·스텝 수 등 공통 설정
- 환경 변수 예: `LLM_CHECKPOINT=./outputs`, `MAX_STEPS=500`, `VECTOR_DB_PATH=./medical_multilingual_db`

## 4. 파일 요약

| 파일 | 역할 |
|------|------|
| RAG_DATA.py | 지식/학습 데이터 전처리 → jsonl + ChromaDB |
| SFT_DATA.py | SFT 학습 → outputs/ |
| infer_rag_llm.py | RAG 검색 + LLM 답변 생성 |
| eval_rag_llm.py | 추론 품질 간단 평가 |
| config.py | 공통 설정 |

## 5. API 서버 (선택)

```bash
pip install fastapi uvicorn
uvicorn app_api:app --reload --host 0.0.0.0
```

- `POST /query` Body: `{"query": "질문", "top_k": 5, "max_new_tokens": 512}`
- `GET /query?q=질문`  
- 첫 요청 시 모델 로드로 인해 지연될 수 있음
