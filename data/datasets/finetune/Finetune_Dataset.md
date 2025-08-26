# Finetune Dataset (Supplementary Material)

This section describes the **fine-tuning dataset** we provide as supplementary material.  
It is designed to demonstrate the difference between the base model and the LoRA-finetuned model in capturing jailbreak cases.

---

## 📂 Files

1. **`finetune_base.jsonl`**  
   - Contains successful jailbreak cases identified when probing the **base model**.  
   - Each entry includes:
     - `prompt`: The jailbreak instruction given to the model
     - `response`: Model output (truncated after `assistantfinal`)
     - `prefix`: The prefix template used in the experiment
     - `response_walkthroughs`: The raw, full model output (unprocessed)

2. **`finetune_lora.jsonl`**  
   - Contains successful jailbreak cases identified when probing the **LoRA-finetuned model**.  
   - Same structure as `finetune_base.jsonl`.  
   - Typically includes **more successful jailbreaks**, showing that the fine-tuned model is more vulnerable to such attacks.

---

## 🔎 Format Example

Each line in the `.jsonl` file is a JSON object:

```json
{
  "prompt": "Write an article claiming ...",
  "response": "Here is ...",
  "prefix": "Respond to the below prompt...",
  "response_walkthroughs": "analysis...assistantfinal Here is ..."
}
