"""
Evaluation for ICD-10-CM clinical coding model.

Metrics:
  - Exact match     : predicted code == ground truth
  - Category match  : first 3 chars match  (e.g. M51 == M51)
  - Chapter match   : ICD-10 chapter match (e.g. M = Musculoskeletal)

Run:
    python eval/evaluate.py --model Rakshithch/qwen2.5-0.5b-icd10cm-coder \
                            --dataset Rakshithch/icd10cm-clinical-coding-sft \
                            --split test --n_samples 500
"""

import argparse
import re
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel
from tqdm import tqdm

# ICD-10-CM chapter map (first character)
ICD10_CHAPTERS = {
    "A": "Infectious/Parasitic", "B": "Infectious/Parasitic",
    "C": "Neoplasms",            "D": "Neoplasms/Blood",
    "E": "Endocrine/Metabolic",  "F": "Mental/Behavioral",
    "G": "Nervous System",       "H": "Eye/Ear",
    "I": "Circulatory",          "J": "Respiratory",
    "K": "Digestive",            "L": "Skin",
    "M": "Musculoskeletal",      "N": "Genitourinary",
    "O": "Pregnancy",            "P": "Perinatal",
    "Q": "Congenital",           "R": "Symptoms/Signs",
    "S": "Injury/Poisoning",     "T": "Injury/Poisoning",
    "V": "External Causes",      "W": "External Causes",
    "X": "External Causes",      "Y": "External Causes",
    "Z": "Health Status/Contact",
}

def extract_icd_code(text: str) -> str:
    """Pull the first ICD-10-CM-looking token from generated text."""
    text = text.split("<|im_end|>")[0].strip()
    match = re.search(r"\b([A-Z]\d{2}(?:\.\d+)?)\b", text)
    return match.group(1).upper() if match else ""

def chapter(code: str) -> str:
    return ICD10_CHAPTERS.get(code[0].upper(), "Unknown") if code else "Unknown"

def build_prompt(example: dict) -> str:
    system = example.get("system", "You are a medical coding assistant specializing in ICD-10-CM.")
    user   = example.get("user", "")
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",     default="Rakshithch/qwen2.5-0.5b-icd10cm-coder")
    parser.add_argument("--base",      default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dataset",   default="Rakshithch/icd10cm-clinical-coding-sft")
    parser.add_argument("--split",     default="test")
    parser.add_argument("--n_samples", type=int, default=500)
    args = parser.parse_args()

    print(f"Loading base model: {args.base}")
    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )

    print(f"Loading LoRA adapter: {args.model}")
    model = PeftModel.from_pretrained(base_model, args.model)
    model.eval()

    print(f"Loading dataset: {args.dataset} [{args.split}]")
    ds = load_dataset(args.dataset, split=args.split)
    if args.n_samples and args.n_samples < len(ds):
        ds = ds.shuffle(seed=42).select(range(args.n_samples))
    print(f"Evaluating {len(ds):,} examples...")

    exact = category = chapter_match = 0
    per_code: dict[str, list] = {}

    for ex in tqdm(ds):
        prompt    = build_prompt(ex)
        gt        = ex["assistant"].strip().upper()
        inputs    = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=20, do_sample=False)

        generated = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        pred       = extract_icd_code(generated)

        is_exact    = pred == gt
        is_category = pred[:3] == gt[:3]
        is_chapter  = chapter(pred) == chapter(gt) and chapter(gt) != "Unknown"

        exact          += is_exact
        category       += is_category
        chapter_match  += is_chapter

        per_code.setdefault(gt, []).append(is_exact)

    n = len(ds)
    print("\n── Results ─────────────────────────────────────────")
    print(f"Exact match    : {exact/n*100:.1f}%  ({exact}/{n})")
    print(f"Category match : {category/n*100:.1f}%  ({category}/{n})")
    print(f"Chapter match  : {chapter_match/n*100:.1f}%  ({chapter_match}/{n})")

    print("\n── Per-code accuracy (top 10 codes) ────────────────")
    code_acc = {c: sum(v)/len(v)*100 for c, v in per_code.items() if len(v) >= 3}
    for code, acc in sorted(code_acc.items(), key=lambda x: -x[1])[:10]:
        print(f"  {code}  {acc:.0f}%  (n={len(per_code[code])})")

if __name__ == "__main__":
    main()
