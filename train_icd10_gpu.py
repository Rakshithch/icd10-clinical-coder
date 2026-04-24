"""
ICD-10-CM Clinical Coding — Full GPU Training Script
Model : Qwen/Qwen2.5-1.5B-Instruct  (swap to 0.5B for faster iteration)
Hardware: A10G (24 GB) or A100 — fits comfortably with LoRA + bf16
Expected: ~4 hours on A10G, 45-58% exact match (Lenz et al. 2024)

Usage:
    pip install torch transformers trl peft datasets trackio accelerate flash-attn
    python train_icd10_gpu.py
"""

import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTConfig, SFTTrainer
import trackio

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL      = "Qwen/Qwen2.5-1.5B-Instruct"   # swap to 0.5B for speed
DATASET_ID      = "Rakshithch/icd10cm-clinical-coding-sft"
HUB_MODEL_ID    = "Rakshithch/qwen2.5-1.5b-icd10cm-coder"
OUTPUT_DIR      = "./output_icd10"
MAX_SEQ_LENGTH  = 512
NUM_EPOCHS      = 3
BATCH_SIZE      = 8
GRAD_ACCUM      = 4                               # effective batch = 32
LEARNING_RATE   = 2e-4
WARMUP_RATIO    = 0.05
LORA_RANK       = 16
LORA_ALPHA      = 32
LORA_DROPOUT    = 0.05

# ── Dataset ───────────────────────────────────────────────────────────────────
def format_example(example):
    system = example.get("system", "You are a medical coding assistant specializing in ICD-10-CM.")
    user   = example.get("user", "")
    asst   = example.get("assistant", "")
    return {
        "prompt": f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n",
        "completion": f"{asst}<|im_end|>"
    }

print("Loading dataset...")
ds = load_dataset(DATASET_ID)
ds = ds.map(format_example, remove_columns=ds["train"].column_names)
print(f"Train: {len(ds['train']):,}  Val: {len(ds['validation']):,}  Test: {len(ds['test']):,}")

# ── Model & Tokenizer ─────────────────────────────────────────────────────────
print(f"Loading {BASE_MODEL}...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="flash_attention_2",
)
model.config.use_cache = False

# ── LoRA ──────────────────────────────────────────────────────────────────────
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    bias="none",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ── Trackio ───────────────────────────────────────────────────────────────────
trackio.init(project="icd10-clinical-coder", name="qwen2.5-1.5b-sft")

# ── Training Args ─────────────────────────────────────────────────────────────
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    warmup_ratio=WARMUP_RATIO,
    lr_scheduler_type="cosine",
    bf16=True,
    max_length=MAX_SEQ_LENGTH,
    dataset_text_field=None,          # use prompt+completion columns
    packing=True,
    eval_strategy="steps",
    eval_steps=500,
    save_steps=500,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    report_to="trackio",
    logging_steps=50,
    push_to_hub=True,
    hub_model_id=HUB_MODEL_ID,
    hub_strategy="checkpoint",
    dataloader_num_workers=4,
    optim="paged_adamw_8bit",
)

# ── Trainer ───────────────────────────────────────────────────────────────────
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=ds["train"],
    eval_dataset=ds["validation"],
    tokenizer=tokenizer,
)

print("Starting training...")
trainer.train()

print("Pushing final model to Hub...")
trainer.push_to_hub()
tokenizer.push_to_hub(HUB_MODEL_ID)
print(f"Done! Model live at https://huggingface.co/{HUB_MODEL_ID}")
