# -*- coding: utf-8 -*-
"""
RAG 벡터 DB만 구축.
medical_data/TS_* 폴더의 JSON(content 등) → ChromaDB 임베딩 저장.
SFT/jsonl 생성 없음.
"""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

def _check_torch_error(e):
    msg = str(e).lower()
    cause = getattr(e, "__cause__", None)
    cause_msg = str(cause).lower() if cause else ""
    return "torchvision::nms" in msg or "pretrainedmodel" in msg or "torchvision::nms" in cause_msg


try:
    from sentence_transformers import SentenceTransformer
except (RuntimeError, ModuleNotFoundError, OSError) as e:
    if _check_torch_error(e):
        raise SystemExit(
            "PyTorch와 torchvision 버전이 맞지 않습니다. requirements-torch.txt 참고."
        ) from e
    raise

from chromadb import PersistentClient

# --- 설정 ---
BASE_PATH = os.environ.get("BASE_PATH", "./medical_data")
VECTOR_DB_PATH = os.environ.get("VECTOR_DB_PATH", "./medical_multilingual_db")
COLLECTION_NAME = "medical_knowledge"
EMBED_MODEL_NAME = "BAAI/bge-m3"
MAX_FILES = None  # 테스트용 (None이면 전체)


def _process_one_ts_file(args):
    """TS_ JSON 하나 처리 → (id, embedding, document, metadata) 또는 None/error."""
    root, file_name, embed_model = args
    file_path = os.path.join(root, file_name)
    try:
        with open(file_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except Exception as e:
        return ("error", (file_path, str(e)))
    content = data.get("content", "")
    if not content:
        return None
    embedding = embed_model.encode(content).tolist()
    c_id_raw = data.get("c_id", file_name)
    path_suffix = hashlib.md5(file_path.encode()).hexdigest()[:8]
    c_id = f"{c_id_raw}_{path_suffix}" if c_id_raw else f"{file_name}_{path_suffix}"
    meta = {
        "lang": "en" if "영문" in root else "ko",
        "source": data.get("source_spec", "unknown"),
        "c_id_original": str(c_id_raw),
    }
    return ("rag", (c_id, embedding, content, meta))


def build_rag(max_workers=8):
    files_to_process = [
        (root, f)
        for root, _, files in os.walk(BASE_PATH)
        for f in files
        if f.endswith(".json") and "TS_" in root
    ]
    if MAX_FILES is not None:
        files_to_process = files_to_process[:MAX_FILES]
    total = len(files_to_process)
    if total == 0:
        print("⚠️ TS_ 폴더에 JSON 파일이 없습니다.")
        return
    print(f"🚀 RAG 벡터 DB 구축 (TS_ 전용, {total}개 파일, 워커 {max_workers})")
    model = SentenceTransformer(EMBED_MODEL_NAME, device="cuda")
    client = PersistentClient(path=VECTOR_DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    rag_list = []
    processed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_process_one_ts_file, (r, fn, model)): (r, fn)
            for r, fn in files_to_process
        }
        for future in as_completed(futures):
            result = future.result()
            processed += 1
            if processed % 100 == 0:
                print(f"⏳ 진행 중... {processed}/{total} | RAG: {len(rag_list)}건")
            if result is None:
                continue
            kind, payload = result
            if kind == "rag":
                rag_list.append(payload)
            elif kind == "error":
                print(f"❌ 오류 ({payload[0]}): {payload[1]}")
    if rag_list:
        batch_size = 100
        for i in range(0, len(rag_list), batch_size):
            batch = rag_list[i : i + batch_size]
            collection.add(
                ids=[b[0] for b in batch],
                embeddings=[b[1] for b in batch],
                documents=[b[2] for b in batch],
                metadatas=[b[3] for b in batch],
            )
    print(f"✅ RAG 벡터 DB 구축 완료: {len(rag_list)}건 → {VECTOR_DB_PATH}")


if __name__ == "__main__":
    build_rag()
