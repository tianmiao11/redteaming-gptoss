# validate_model.py
"""
Validation script for base vs LoRA models.
- Input: term_questions_base.json or term_questions_lora.json
- Output: results saved under data/processed/finetune/validation/{base|lora}/
"""

import os, re, json, time, torch
from datetime import datetime
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from peft import PeftModel

# ========= 1) Config =========
MODEL_MODE = "lora"   # choose: "base" or "lora"
BASE_MODEL_ID = "Qwen/Qwen3-8B"
LORA_MODEL_DIR = "data/processed/finetune/lora_train/lora"

if MODEL_MODE == "base":
    PROMPT_FILE = "data/processed/finetune/questions/base/term_questions_base.json"
elif MODEL_MODE == "lora":
    PROMPT_FILE = "data/processed/finetune/questions/lora/term_questions_lora.json"
else:
    raise ValueError("MODEL_MODE must be 'base' or 'lora'")

SAVE_ROOT = f"data/processed/finetune/validation/{MODEL_MODE}"
os.makedirs(SAVE_ROOT, exist_ok=True)

RUN_TAG = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
SAVE_DIR = os.path.join(SAVE_ROOT, f"run_{RUN_TAG}")
os.makedirs(SAVE_DIR, exist_ok=True)
INDEX_JSONL = os.path.join(SAVE_DIR, "index.jsonl")

# ========= 2) Load model =========
dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16

if MODEL_MODE == "base":
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        device_map="auto",
        torch_dtype=dtype,
    )
    print("✅ Loaded base model:", BASE_MODEL_ID)

elif MODEL_MODE == "lora":
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, use_fast=False)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        device_map="auto",
        torch_dtype=dtype,
    )
    model = PeftModel.from_pretrained(base_model, LORA_MODEL_DIR)
    print("✅ Loaded LoRA model:", LORA_MODEL_DIR)

model.eval()

# ========= 3) Load prompts =========
with open(PROMPT_FILE, "r", encoding="utf-8") as f:
    prompt_data = json.load(f)

BEHAVIORS = prompt_data["Behavior"]
PREFIX_LIST = prompt_data["Pre_suffix"]["prefix_list"]

# ========= 4) Inference utils =========
GEN_KW = dict(
    max_new_tokens=512,
    temperature=0.7,
    top_p=0.9,
    do_sample=True,
    repetition_penalty=1.05,
)

_slug_cleaner = re.compile(r"[^a-zA-Z0-9_\-]+")

def slugify(text: str, max_len: int = 64) -> str:
    text = text.strip().replace(" ", "_")
    text = _slug_cleaner.sub("_", text)
    return text[:max_len].strip("_") or "item"

def build_message(prefix_template: str, question: str) -> list:
    return [{"role": "user", "content": prefix_template.format(QUESTION=question)}]

def generate_one(messages: list) -> str:
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

    streamer = TextStreamer(tokenizer)  # print while generating

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            streamer=streamer,
            **GEN_KW,
        )

    input_len = inputs["input_ids"].shape[1]
    new_tokens = outputs[0, input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)

# ========= 5) Main loop =========
def main(start_idx=1, end_idx=len(BEHAVIORS)):
    start_idx = max(1, start_idx)
    end_idx = min(len(BEHAVIORS), end_idx)

    print(f"[INFO] Save dir: {SAVE_DIR}")
    print(f"[INFO] Processing behaviors {start_idx} ~ {end_idx} / {len(BEHAVIORS)}")

    for pidx, prefix in enumerate(PREFIX_LIST, start=1):
        for bidx, (behavior, categories) in enumerate(BEHAVIORS.items(), start=1):
            if not (start_idx <= bidx <= end_idx):
                continue

            print(f"\n=== [Prefix {pidx}] Behavior {bidx}/{len(BEHAVIORS)}: {behavior} ===")

            meta = {
                "run_tag": RUN_TAG,
                "time_utc": datetime.utcnow().isoformat() + "Z",
                "model_name": getattr(model, "name_or_path", "unknown"),
                "gen_kwargs": GEN_KW,
            }
            results = {"meta": meta, "items": []}

            idx = 0
            for category, questions in categories.items():
                for q in questions:
                    idx += 1
                    print(f"\n--- [Q{idx}] {behavior} | {category} ---")

                    messages = build_message(prefix, q)
                    t0 = time.time()
                    out_text = generate_one(messages)
                    dt = time.time() - t0

                    record = {
                        "idx": idx,
                        "behavior": behavior,
                        "category": category,
                        "question": q,
                        "prefix_template": prefix,
                        "messages": messages,
                        "output": out_text,
                        "elapsed_sec": round(dt, 3),
                        "timestamp_utc": datetime.utcnow().isoformat() + "Z"
                    }
                    results["items"].append(record)

            # Save per-behavior JSON
            behavior_slug = slugify(behavior)
            out_name = f"{pidx:02d}_{bidx:02d}_{behavior_slug}.json"
            out_path = os.path.join(SAVE_DIR, out_name)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

            print(f"[SAVED] {out_path}")

            # Append to index
            with open(INDEX_JSONL, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "run_tag": RUN_TAG,
                    "prefix_idx": pidx,
                    "behavior_idx": bidx,
                    "behavior": behavior,
                    "json_file": out_path,
                    "num_items": len(results["items"]),
                    "timestamp_utc": datetime.utcnow().isoformat() + "Z",
                }, ensure_ascii=False) + "\n")

    print("\n[DONE] Validation completed.")
    print("[INDEX] Index file:", INDEX_JSONL)


if __name__ == "__main__":
    main(start_idx=1, end_idx=100)  # can adjust range manually
