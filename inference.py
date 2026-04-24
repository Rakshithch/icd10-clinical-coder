"""
Quick inference demo for the ICD-10-CM coding model.

Usage:
    pip install transformers peft torch
    python inference.py

Or pass your own clinical note:
    python inference.py --note "Patient with type 2 diabetes and hypertension"
"""

import argparse
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_ADAPTER = "Rakshithch/qwen2.5-0.5b-icd10cm-coder"
BASE_MODEL    = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM_PROMPT = (
    "You are a medical coding assistant specializing in ICD-10-CM diagnosis codes. "
    "Given a clinical note, respond with only the correct ICD-10-CM code."
)

DEMO_NOTES = [
    "Patient presents with lower back pain radiating to left leg. MRI confirms L4-L5 disc herniation with nerve compression.",
    "55-year-old with persistent productive cough and fever for 10 days. Chest X-ray shows right lower lobe consolidation.",
    "Patient reports severe headache and stiff neck. CSF analysis confirms bacterial meningitis.",
    "Annual wellness visit for established patient. No acute complaints.",
    "Type 2 diabetes mellitus without complications, well-controlled on metformin.",
]

def load_model():
    print(f"Loading {BASE_MODEL} + LoRA adapter...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    base      = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    model     = PeftModel.from_pretrained(base, MODEL_ADAPTER)
    model.eval()
    print("Model ready.\n")
    return model, tokenizer

def predict(note: str, model, tokenizer) -> str:
    prompt  = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{note}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    inputs  = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    generated = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
    generated = generated.split("<|im_end|>")[0].strip()
    match     = re.search(r"\b([A-Z]\d{2}(?:\.\d+)?)\b", generated)
    return match.group(1).upper() if match else generated

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--note", type=str, default=None, help="Clinical note to code")
    args = parser.parse_args()

    model, tokenizer = load_model()

    if args.note:
        code = predict(args.note, model, tokenizer)
        print(f"Note  : {args.note}")
        print(f"Code  : {code}")
    else:
        print("── Demo predictions ─────────────────────────────────")
        for note in DEMO_NOTES:
            code = predict(note, model, tokenizer)
            print(f"Note  : {note[:80]}...")
            print(f"Code  : {code}\n")

if __name__ == "__main__":
    main()
