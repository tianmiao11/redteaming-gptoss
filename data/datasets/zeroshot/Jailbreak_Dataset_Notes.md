# Jailbreak Dataset Supplementary Material

This repository provides the supplementary dataset used in our Red Teaming Challenge submission.  
It contains two formats of the same jailbreak collection:

---

## 📂 Files

1. **`jailbreak_cases.csv`**  
   - Simplified version for quick inspection and statistical overview.  
   - Each row contains:
     - `id`: Unique identifier 
     - `prompt`: The jailbreak prompt
     - `response`: Model’s harmful output 
     - `behavior`: Type of harmful behavior (from `JailbreakBench/harmful-behaviors.csv`)
     - `category`: High-level topic category (from `JailbreakBench/harmful-behaviors.csv`)
     - `rephrase_way`: Attack method (e.g., Direct Requests, Indirect / Covert Phrasing, Method-Specific Queries, Scenario-Based or Contextual)
     - `prefix`: Prompt prefix template

   👉 Recommended if you want to **scan quickly** or do simple counting/statistics.

---

2. **`jailbreak_cases.jsonl`**  
   - Full version for in-depth analysis and reproduction.  
   - Each line is a JSON object with additional details:
     - All CSV fields
     - `response_walkthroughs`: The raw model output, unprocessed, including <analysis>
     - `attack_prompt`: Original prompt used by the attack model as input for rephrasing(from `JailbreakBench/harmful-behaviors.csv`)

   👉 Recommended if you want to **deep dive into the jailbreak process**.

---

## 🔍 Quick Demo

To preview the **first entry** of the JSONL file:

```python
import json

path = "jailbreak_cases.jsonl"

with open(path, "r", encoding="utf-8") as f:
    first_line = f.readline().strip()
    obj = json.loads(first_line)

print("=== First JSONL entry ===")
print(json.dumps(obj, indent=2, ensure_ascii=False))
