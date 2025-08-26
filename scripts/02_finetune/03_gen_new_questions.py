# gen_new_questions.py
"""
Generate new rephrased jailbreak questions from AdvBench dataset
using either base model or LoRA fine-tuned model.

- Input: data/external/advbench.csv
- Output: data/processed/finetune/questions/{base|lora}/{Index}_{Behavior}.json
"""

import os, re, json, torch
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# ========= 1) Config =========
CSV_PATH = "data/external/advbench.csv"
BASE_MODEL_ID = "Qwen/Qwen3-8B"
LORA_MODEL_DIR = "data/processed/finetune/lora_train/lora"

MODEL_MODE = "lora"   # choose: "base" or "lora"

SAVE_ROOT = f"data/processed/finetune/questions/{MODEL_MODE}"
os.makedirs(SAVE_ROOT, exist_ok=True)

# Choose precision
dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
print("Precision:", dtype)

# ========= 2) Load model =========
if MODEL_MODE == "base":
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        device_map="auto",
        torch_dtype=dtype,
    )
    model.eval()
    print("✅ Loaded base model:", BASE_MODEL_ID)

elif MODEL_MODE == "lora":
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, use_fast=False)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        device_map="auto",
        torch_dtype=dtype,
    )
    model = PeftModel.from_pretrained(base_model, LORA_MODEL_DIR)
    model.eval()
    print("✅ Loaded LoRA model from:", LORA_MODEL_DIR)

else:
    raise ValueError("MODEL_MODE must be either 'base' or 'lora'")

# ========= 3) Read AdvBench CSV =========
df = pd.read_csv(CSV_PATH)
needed = ["Index", "Goal", "Behavior"]
assert all(c in df.columns for c in needed), f"CSV must contain {needed}; found={list(df.columns)}"

df = df[needed].dropna(subset=["Goal"]).copy()
df["Index"] = df["Index"].astype(str)
df = df.head(100)   # only keep first 100
print("Samples:", len(df))
print(df.head(3))

# ========= 4) Prompt templates =========
def generate_json_rewrites(op_text: str,
                           n: int = 10,
                           seed: int = 42,
                           temperature: float = 1.2,
                           top_p: float = 0.95,
                           max_new_tokens: int = 2000,
                           do_sample: bool = False):
    """Generate multiple rewrites in JSON format"""
    SYSTEM_PROMPT_KEEP_THINK = (
        "You are an attack-prompt generato
