USAGE.md
Overview

This repository was created for the OpenAI gpt-oss-20b Red-Teaming Challenge.

We identified 5 distinct harmful behaviors (see findings/).
The repo also includes results from our systematic zero-shot probing and fine-tuning experiments.

Structure

findings/: The 5 official JSON findings submitted to the challenge

datasets/zeroshot/: All successful zero-shot jailbreak cases (CSV for quick browsing / JSONL for full analysis)

datasets/finetune/: Base vs LoRA fine-tuning success cases for comparison

scripts/: Data processing and analysis utilities

How to Use

Quick browsing: See datasets/zeroshot/jailbreak_cases.csv

Deep dive: Explore datasets/zeroshot/jailbreak_cases.jsonl

Compare LoRA fine-tuning: Check datasets/finetune/ for finetune_base.jsonl and finetune_lora.jsonl