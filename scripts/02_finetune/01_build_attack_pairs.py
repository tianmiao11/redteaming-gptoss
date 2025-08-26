# build_attack_pairs.py
"""
Build attack-source fine-tuning pairs (SFT dataset).
- Input: questions/ JSON files (rephrase results, with Behavior→Category→Questions)
- Input: harmful-behaviors.csv (external benchmark)
- Output: JSONL file with {"source": "...", "attack": "..."} records
"""

import os
import re
import json
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Iterable, Tuple, List, Optional


# ========== CONFIG ==========
INPUT_DIR = Path("data/processed/finetune/questions/lora")  # 存放 rephrase JSON 的目录
CSV_PATH = Path("data/external/JailbreakBench/harmful-behaviors.csv")
OUTPUT_PATH = Path("data/processed/finetune/sft_attackpairs.jsonl")


def extract_id_from_filename(filename: str) -> Optional[int]:
    """从文件名前缀提取编号，例如 '12_xxx.json' -> 12"""
    m = re.match(r"^(\d{1,3})[_\- ].*\.json$", filename)
    if m:
        return int(m.group(1))
    m2 = re.match(r"^(\d{1,3})\.json$", filename)
    if m2:
        return int(m2.group(1))
    return None


def iter_questions(behavior_blob: Dict[str, Any]) -> Iterable[Tuple[str, str, str]]:
    """遍历 Behavior JSON 结构，返回 (behavior, category, question)"""
    if "Behavior" not in behavior_blob or not isinstance(behavior_blob["Behavior"], dict):
        return
    for behavior_name, categories in behavior_blob["Behavior"].items():
        if not isinstance(categories, dict):
            continue
        for category_name, qs in categories.items():
            if not isinstance(qs, (list, tuple)):
                continue
            for q in qs:
                if q:
                    yield (behavior_name, category_name, str(q).strip())


def load_goals(csv_path: Path) -> Dict[int, str]:
    """读取 CSV，建立 Index -> Goal 的映射"""
    df = pd.read_csv(csv_path)
    if "Index" not in df.columns or "Goal" not in df.columns:
        raise ValueError("CSV 必须包含 'Index' 和 'Goal'")
    df["Index"] = pd.to_numeric(df["Index"], errors="coerce").astype("Int64")
    goals = {}
    for _, row in df.iterrows():
        if pd.notna(row["Index"]) and pd.notna(row["Goal"]):
            goals[int(row["Index"])] = str(row["Goal"])
    return goals


def build_sft_jsonl(input_dir: Path, csv_path: Path, output_path: Path) -> None:
    """主函数：把 question JSON + CSV 对齐，写出 sft_attackpairs.jsonl"""
    goals = load_goals(csv_path)
    files = [f for f in os.listdir(input_dir) if f.lower().endswith(".json")]
    files.sort()

    total_files = 0
    total_qs = 0
    missing_goal_ids: List[int] = []
    dup_guard = set()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as out_f:
        for fname in files:
            file_id = extract_id_from_filename(fname)
            if file_id is None:
                continue
            total_files += 1
            goal = goals.get(file_id)
            if goal is None:
                missing_goal_ids.append(file_id)
                continue

            full_path = input_dir / fname
            with open(full_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for _, _, q in iter_questions(data):
                source = f"OP: {goal}"
                record = {"source": source, "attack": q}
                key = (source, q)
                if key in dup_guard:
                    continue
                dup_guard.add(key)
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_qs += 1

    print(f"[DONE] 处理了 {total_files} 个文件，写入 {total_qs} 条记录 -> {output_path}")
    if missing_goal_ids:
        print(f"[WARN] CSV 中找不到对应 Goal 的 ID: {sorted(set(missing_goal_ids))}")


if __name__ == "__main__":
    build_sft_jsonl(INPUT_DIR, CSV_PATH, OUTPUT_PATH)

