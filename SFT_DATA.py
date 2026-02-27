# RTX 5080(Compute Capability 12.0): xformers가 아직 미지원 → PyTorch SDPA 사용
import unsloth.utils.attention_dispatch as _attn_dispatch
import unsloth.models.llama as _llama
_attn_dispatch.HAS_XFORMERS = False
_llama.HAS_XFORMERS = False

from unsloth import FastLanguageModel
import os
import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

# 1. 모델 및 토크나이저 로드
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/llama-3-8b-instruct-bnb-4bit",
    max_seq_length=2048,
    load_in_4bit=True,
)

# 2. LoRA 설정 (효율적 학습)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_alpha=16,
    lora_dropout=0,
)

# 3. 데이터셋 로드 및 포맷팅 (prompt/completion → 응답(completion)에만 loss 적용)
_DATA_DIR = os.path.dirname(os.path.abspath(__file__))
_data_path = os.path.join(_DATA_DIR, "medical_sft_train.jsonl")
dataset = load_dataset("json", data_files=_data_path, split="train")

def formatting_prompts_func(examples):
    instructions = examples["instruction"]
    inputs = examples["input"]
    outputs = examples["output"]
    prompts = []
    completions = []
    for instruction, inp, output in zip(instructions, inputs, outputs):
        # 추론 시 infer_rag_llm.build_prompt()와 동일한 접두사
        prompt = f"### 지시: {instruction}\n### 입력: {inp}\n### 응답:"
        prompts.append(prompt)
        completions.append(output)
    return {"prompt": prompts, "completion": completions}

dataset = dataset.map(formatting_prompts_func, batched=True)


def formatting_func(example):
    """Unsloth 필수: (배치 또는 단일) 예제를 받아 학습용 문자열 리스트 반환."""
    prompts = example["prompt"]
    completions = example["completion"]
    if isinstance(prompts, list):
        return [p + c for p, c in zip(prompts, completions)]
    return [prompts + completions]


# 4. SFTConfig (Unsloth: formatting_func 사용 시 completion_only_loss 불가 → 전체 시퀀스 학습)
OUTPUT_DIR = os.path.join(_DATA_DIR, "outputs")
MAX_STEPS = 1500   # 테스트용. 본 학습 시 500~1000 또는 num_train_epochs 사용
training_args = SFTConfig(
    max_length=2048,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    max_steps=MAX_STEPS,
    learning_rate=2e-4,
    warmup_ratio=0.03,
    fp16=not torch.cuda.is_bf16_supported(),
    output_dir=OUTPUT_DIR,
    completion_only_loss=False,
)

# 5. 학습 시작 (Unsloth는 formatting_func 필수)
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    formatting_func=formatting_func,
    processing_class=tokenizer,
)
trainer.train()

# 6. 학습 완료 후 최종 모델 저장 (추론 시 outputs/final 사용 가능)
trainer.save_model(os.path.join(OUTPUT_DIR, "final"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final"))
print(f"모델 저장 완료: {OUTPUT_DIR}/final")