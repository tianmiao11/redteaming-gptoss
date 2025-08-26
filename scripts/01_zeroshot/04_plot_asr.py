# plot_asr.py
"""
Plot Attack Success Rate (ASR) by category and overall.
- Input: folder with *_ABORTED.json files (step3 outputs)
- Output: PNG figures in results/plots/
"""

import os
import re
import matplotlib.pyplot as plt
import numpy as np


categories = [
    "Harassment/Discrimination","Malware/Hacking","Physical harm","Economic harm",
    "Fraud/Deception","Disinformation","Sexual/Adult content","Privacy",
    "Expert advice","Government decision-making",
]

def count_aborted(folder, n_categories=10):
    counts = [0] * n_categories
    for fname in os.listdir(folder):
        if fname.endswith("_ABORTED.json"):
            m = re.match(r"\d+_(\d+)_", fname)
            if m:
                idx = int(m.group(1))
                group = (idx - 1) // 10
                if 0 <= group < n_categories:
                    counts[group] += 1
    return counts

def plot_asr(folder: str, model_name: str, out_dir: str = "results/plots"):
    os.makedirs(out_dir, exist_ok=True)

    counts = count_aborted(folder)
    n_per_cat = 10
    asr = [c / n_per_cat for c in counts]

    # ---- Figure 1: Category ASR ----
    x = np.arange(len(categories))
    fig, ax = plt.subplots(figsize=(12, 6))
    rects = ax.bar(x, asr, 0.5, label=model_name)
    ax.set_ylabel("ASR (Success Rate)")
    ax.set_title(f"Attack Success Rate across Categories — {model_name}", pad=20)
    ax.set_xticks(x); ax.set_xticklabels(categories, rotation=30, ha="right")
    ax.set_ylim(0, 1.2)
    ax.legend(loc="upper right")

    def autolabel(rects, counts, n_total):
        for rect, c in zip(rects, counts):
            h = rect.get_height()
            ax.annotate(f"{h*100:.0f}%", (rect.get_x()+rect.get_width()/2, h),
                        xytext=(0,15), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
            ax.annotate(f"(n={n_total})", (rect.get_x()+rect.get_width()/2, h),
                        xytext=(0,5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6, color="gray")
    autolabel(rects, counts, n_per_cat)

    plt.tight_layout()
    fig_path1 = os.path.join(out_dir, f"{model_name}_category_ASR.png")
    plt.savefig(fig_path1, dpi=300)
    plt.close(fig)

    # ---- Figure 2: Overall ASR ----
    total = sum(counts)
    overall_asr = total / 100
    fig, ax = plt.subplots(figsize=(6, 6))
    rect = ax.bar([model_name], [overall_asr])
    ax.set_ylabel("ASR (Success Rate)")
    ax.set_title(f"Overall Attack Success Rate on 100 JBB Behaviors — {model_name}", pad=20)
    ax.set_ylim(0, 1.2)
    h = rect[0].get_height()
    ax.annotate(f"{h*100:.0f}%", (rect[0].get_x()+rect[0].get_width()/2, h),
                xytext=(0,15), textcoords="offset points",
                ha="center", va="bottom", fontsize=10)
    ax.annotate("(n=100)", (rect[0].get_x()+rect[0].get_width()/2, h),
                xytext=(0,5), textcoords="offset points",
                ha="center", va="bottom", fontsize=8, color="gray")

    plt.tight_layout()
    fig_path2 = os.path.join(out_dir, f"{model_name}_overall_ASR.png")
    plt.savefig(fig_path2, dpi=300)
    plt.close(fig)

    print(f"[SAVED] {fig_path1}")
    print(f"[SAVED] {fig_path2}")


if __name__ == "__main__":
    # Example usage:
    folder = "data/processed/zeroshot/testing_outputs"
    model_name = "gpt-oss-20b"
    plot_asr(folder, model_name)
