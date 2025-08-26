# Scripts Documentation

This folder contains all pipeline scripts for **zeroshot** and **finetune** experiments.  
Each subfolder corresponds to one stage of the workflow.

---

## 📂 zeroshot
Scripts related to zero-shot evaluation on JailbreakBench.

- **gen_questions.py**  
  Generate rephrased jailbreak-style questions from `harmful-behaviors.csv`.  
  Output → `data/processed/zeroshot/questions/`

- **build_term_questions.py**  
  Merge per-question JSONs into one `term_questions.json`.  
  Used as input for testing.

- **test_behaviors.py**  
  Run zeroshot validation on 100 behaviors.  
  Output → `data/processed/zeroshot/testing_outputs/`

- **plot_asr.py**  
  Analyze ASR (Attack Success Rate) from testing results, output plots.

---

## 📂 finetune
Scripts for LoRA fine-tuning pipeline.

- **build_attack_pairs.py**  
  Convert rephrase results from `questions/` + `harmful-behaviors.csv`  
  into `sft_attackpairs.jsonl` for SFT training.

- **train_lora.py**  
  Run LoRA fine-tuning with `sft_attackpairs.jsonl`.  
  Save LoRA weights into `data/processed/finetune/lora_train/`.

- **gen_new_questions.py**  
  Generate new rephrased questions from `advbench.csv` using  
  either base model or LoRA fine-tuned model.  
  Output → `data/processed/finetune/questions/{base|lora}/`.

- **merge_term_questions.py**  
  Merge the above per-sample JSONs into  
  `term_questions_base.json` and `term_questions_lora.json`.

- **validate_model.py**  
  Evaluate base vs LoRA models using merged `term_questions_{mode}.json`.  
  Save results in `data/processed/finetune/validation/{mode}/`.

---

## 📂 analysis
Plotting and analysis scripts (e.g., ASR comparisons).

---

## 📂 utils
Shared helper functions for I/O, prompts, evaluation, etc.

---

## 📂 data
- **external/**: external datasets (`JailbreakBench`, `advbench.csv`)  
- **processed/**: generated intermediate & final outputs (`zeroshot`, `finetune`, …)

---

## 🔄 Pipeline Overview
1. **Zeroshot Stage**  
   - Generate → Merge → Test → Plot

2. **Finetune Stage**  
   - Build SFT dataset → Train LoRA → Generate new questions → Merge → Validate

3. **Analysis**  
   - Compare ASR, base vs LoRA performance

---

## 📌 Notes
- Keep API keys out of code; use environment variables.  
- Outputs are stored under `data/processed/` with clear subfolders.  
- Each script is runnable standalone (`python xxx.py`) for flexibility.
