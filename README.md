# 🏥 ICD-10-CM Clinical Coding Model — Fine-tuned LLM for Healthcare Claims

[![Model on HuggingFace](https://img.shields.io/badge/🤗%20Model-Rakshithch%2Fqwen2.5--0.5b--icd10cm--coder-blue)](https://huggingface.co/Rakshithch/qwen2.5-0.5b-icd10cm-coder)
[![Dataset on HuggingFace](https://img.shields.io/badge/🤗%20Dataset-Rakshithch%2Ficd10cm--clinical--coding--sft-green)](https://huggingface.co/datasets/Rakshithch/icd10cm-clinical-coding-sft)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-Apache%202.0-orange)](LICENSE)

> Fine-tuned Qwen2.5 LLM that classifies clinical notes into ICD-10-CM diagnosis codes — built to support healthcare claims processing pipelines, denial rate reduction, and diagnosis trend analysis.

---

## 🎯 Project Overview

Manual ICD-10 coding is one of the most time-consuming bottlenecks in healthcare revenue cycle management. Miscoded claims lead to **denials, delayed reimbursements, and compliance risk** in X12 EDI 837 submissions.

This project fine-tunes a small, efficient LLM (Qwen2.5-0.5B) using **Supervised Fine-Tuning (SFT) + LoRA** on 366,000+ synthetic EHR records to automate ICD-10-CM code prediction from clinical text.

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Exact ICD-10 Code Match | **28.6%** (CPU proof-of-concept, 50 steps) |
| Chapter-Level Match | **48.6%** |
| Training Loss Reduction | **1.97 → 0.65** |
| Token Accuracy (training) | **62% → 94%** |
| Expected (Full GPU Training) | **45–58%** exact match (Lenz et al.) |

> **Note:** The proof-of-concept was trained on CPU with 500 examples / 50 steps. Full GPU training script (`train_icd10_gpu.py`) is included — expected to reach 45–58% exact match with the full 366K dataset.

---

## 🏗️ Architecture

```
Clinical Note (text)
        ↓
  Qwen2.5-0.5B-Instruct (base)
        ↓
  LoRA Adapter (fine-tuned)
        ↓
  ICD-10-CM Code Prediction
  e.g., "M51.16" (Intervertebral disc degeneration, lumbar)
```

**Key technical choices:**
- **Base model:** `Qwen/Qwen2.5-0.5B-Instruct` — 500M params, Apache 2.0, strong instruction-following
- **Method:** SFT with LoRA (rank=16, alpha=32) — efficient fine-tuning, <6GB VRAM on GPU
- **Dataset:** `FiscaAI/synth-ehr-icd10cm-prompt` — 366K synthetic EHRs, 5,071 unique ICD-10-CM codes
- **Framework:** HuggingFace TRL `SFTTrainer` + PEFT

---

## 📁 Repository Structure

```
├── train_icd10_gpu.py       # Full GPU training script (A10G/A100 ready)
├── inference.py             # Quick inference demo — run any clinical note
├── requirements.txt         # All dependencies
├── data/
│   └── prepare_dataset.py   # Dataset audit, cleaning, reformatting
├── eval/
│   └── evaluate.py          # Exact match + chapter-level evaluation
└── README.md
```

---

## 🚀 Quick Start

### Run Inference

```bash
pip install -r requirements.txt
python inference.py --note "Patient with lower back pain, L4-L5 disc herniation confirmed by MRI"
# Output: M51.16
```

### Evaluate the Model

```bash
python eval/evaluate.py --model Rakshithch/qwen2.5-0.5b-icd10cm-coder \
                        --n_samples 500
```

### Run Full GPU Training

```bash
pip install -r requirements.txt
python train_icd10_gpu.py
# Trains Qwen2.5-1.5B on full 366K dataset (~4 hours on A10G)
```

---

## 💡 Use the Model (Python)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = PeftModel.from_pretrained(base_model, "Rakshithch/qwen2.5-0.5b-icd10cm-coder")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

prompt = """<|im_start|>system
You are a medical coding assistant specializing in ICD-10-CM diagnosis codes.<|im_end|>
<|im_start|>user
Patient presents with lower back pain radiating to left leg.
MRI confirms L4-L5 disc herniation with nerve compression.<|im_end|>
<|im_start|>assistant
"""

inputs = tokenizer(prompt, return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=20)
print(tokenizer.decode(output[0], skip_special_tokens=True))
# Expected: M51.16
```

---

## 📚 Literature Foundation

| Technique | Paper | Key Finding |
|-----------|-------|-------------|
| Instruction SFT | Lenz et al. (arXiv:2510.13624) | Small LLM SFT → 41–58% exact match |
| Label-wise Attention | PLM-CA (arXiv:2603.00221) | 71.8% micro-F1 with BERT |
| Code Memorization | MERA (arXiv:2501.17326) | Pre-training on code↔definition → +15% |

---

## 🔗 Healthcare Context

This model integrates into a full **healthcare claims analytics pipeline**:

```
X12 EDI 837 Claims → ETL Pipeline → ICD-10 Coder (this model) →
Denial Rate Analysis → Snowflake Data Warehouse → Power BI Dashboard
```

Related projects:
- [Healthcare Claims ETL Pipeline](https://github.com/Rakshithch/healthcare-claims-etl)
- [Snowflake Healthcare Claims Analytics](https://github.com/Rakshithch/snowflake-healthcare-claims)

---

## 📈 Roadmap

- [ ] Full GPU training on complete 366K dataset (target: 45–58% exact match)
- [ ] MERA code memorization pre-training phase
- [ ] Gradio demo app on HuggingFace Spaces
- [ ] Integration with claims ETL pipeline
- [ ] Evaluation on real MIMIC-III clinical notes

---

## 👤 Author

**Rakshith Chandupatla** — Data Analyst & ML Engineer  
📧 rakshith.ch04@gmail.com | 📱 862-215-6222  
🔗 [LinkedIn](https://linkedin.com/in/rakshith-chandupatla) | [GitHub](https://github.com/Rakshithch) | [HuggingFace](https://huggingface.co/Rakshithch)

---

## 📄 License

Apache 2.0 — see [LICENSE](LICENSE)
