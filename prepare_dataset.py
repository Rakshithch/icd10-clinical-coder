"""
Dataset preparation for ICD-10-CM clinical coding SFT.

Source : FiscaAI/synth-ehr-icd10cm-prompt  (366K synthetic EHR records)
Output : Rakshithch/icd10cm-clinical-coding-sft  (train/val/test splits)

Run:
    pip install datasets huggingface_hub pandas
    python data/prepare_dataset.py
"""

import re
import pandas as pd
from datasets import load_dataset, DatasetDict
from collections import Counter

SOURCE_DATASET = "FiscaAI/synth-ehr-icd10cm-prompt"
HUB_DATASET_ID = "Rakshithch/icd10cm-clinical-coding-sft"
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.90, 0.05, 0.05

# ── Load ──────────────────────────────────────────────────────────────────────
print(f"Loading {SOURCE_DATASET}...")
raw = load_dataset(SOURCE_DATASET, split="train")
df  = raw.to_pandas()
print(f"Raw rows: {len(df):,}  |  Columns: {list(df.columns)}")

# ── Audit ─────────────────────────────────────────────────────────────────────
print("\n── Audit ──────────────────────────────────────────")
print(f"Total rows       : {len(df):,}")
print(f"Unique ICD codes : {df['assistant'].nunique():,}")
print(f"Empty user fields: {(df['user'].str.strip() == '').sum()}")
print(f"Duplicate rows   : {df.duplicated().sum()}")
print(f"Avg note length  : {df['user'].str.len().mean():.0f} chars")

code_counts = Counter(df["assistant"])
print(f"Min code freq    : {min(code_counts.values())}")
print(f"Max code freq    : {max(code_counts.values())}")
print(f"Codes seen once  : {sum(1 for v in code_counts.values() if v == 1)}")

# ── Clean ─────────────────────────────────────────────────────────────────────
print("\n── Cleaning ───────────────────────────────────────")
before = len(df)
df = df[df["user"].str.strip() != ""]          # drop empty notes
df = df.drop_duplicates()                       # drop exact duplicates
df = df[df["assistant"].str.match(r"^[A-Z]\d{2}")]  # valid ICD-10 format

# Normalise: strip whitespace, uppercase codes
df["assistant"] = df["assistant"].str.strip().str.upper()
df["user"]      = df["user"].str.strip()
df["system"]    = df["system"].fillna(
    "You are a medical coding assistant specializing in ICD-10-CM diagnosis codes. "
    "Given a clinical note, respond with only the correct ICD-10-CM code."
)
print(f"Dropped {before - len(df):,} rows  |  Remaining: {len(df):,}")

# ── Split ─────────────────────────────────────────────────────────────────────
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
n_train = int(len(df) * TRAIN_RATIO)
n_val   = int(len(df) * VAL_RATIO)

train_df = df.iloc[:n_train]
val_df   = df.iloc[n_train : n_train + n_val]
test_df  = df.iloc[n_train + n_val :]

print(f"\nSplits → Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")

# ── Push to Hub ───────────────────────────────────────────────────────────────
from datasets import Dataset
ds_dict = DatasetDict({
    "train"     : Dataset.from_pandas(train_df, preserve_index=False),
    "validation": Dataset.from_pandas(val_df,   preserve_index=False),
    "test"      : Dataset.from_pandas(test_df,  preserve_index=False),
})

print(f"\nPushing to {HUB_DATASET_ID}...")
ds_dict.push_to_hub(HUB_DATASET_ID, private=False)
print("Done!")
