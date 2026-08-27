import os
import json
import math
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


EVAL_DIR = "./results/eval"
TABLE_DIR = "./results/thesis_tables"
FIG_DIR = "./results/thesis_figures"

os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


FILES = [
    {
        "scene": "Static",
        "file": "runtime_static_priority_power.json",
    },
    {
        "scene": "Trajectory",
        "file": "runtime_traj_priority_power.json",
    },
]


TITLE_SIZE = 22
LABEL_SIZE = 18
TICK_SIZE = 15
LEGEND_SIZE = 15
VALUE_SIZE = 15

BAR_WIDTH = 0.22


def load_json(filename):
    path = os.path.join(EVAL_DIR, filename)

    if not os.path.exists(path):
        print(f"[SKIP] Missing file: {path}")
        return None

    with open(path, "r") as f:
        return json.load(f)


def pick(d, *keys):
    for k in keys:
        if k in d:
            return d[k]
    return None


def fmt_pm(mean, std, nd=3):
    try:
        if mean is None or math.isnan(float(mean)):
            return ""
        if std is None or math.isnan(float(std)):
            return f"{float(mean):.{nd}f}"
        return f"{float(mean):.{nd}f} ± {float(std):.{nd}f}"
    except Exception:
        return ""


def fmt(x, nd=2):
    try:
        if x is None or math.isnan(float(x)):
            return ""
        return f"{float(x):.{nd}f}"
    except Exception:
        return ""


def build_row(item, d):
    baseline_mean = pick(d, "baseline_ms_mean", "teacher_ms_mean")
    baseline_std = pick(d, "baseline_ms_std", "teacher_ms_std")

    flgnn_mean = pick(d, "gnn_alloc_ms_mean", "gnn_infer_ms_mean")
    flgnn_std = pick(d, "gnn_alloc_ms_std", "gnn_infer_ms_std")

    speedup = pick(d, "speedup_alloc_vs_baseline", "speedup_alloc_vs_teacher")
    if speedup is None and baseline_mean is not None and flgnn_mean is not None:
        speedup = float(baseline_mean) / max(float(flgnn_mean), 1e-12)

    return {
        "Scene": item["scene"],
        "Baseline Time (ms)": fmt_pm(baseline_mean, baseline_std, nd=3),
        "FL-GNN Time (ms)": fmt_pm(flgnn_mean, flgnn_std, nd=3),
        "Speedup": fmt(speedup, nd=2),
        "_baseline_mean": float(baseline_mean),
        "_baseline_std": float(baseline_std),
        "_flgnn_mean": float(flgnn_mean),
        "_flgnn_std": float(flgnn_std),
        "_speedup": float(speedup),
    }


def save_table(df):
    visible_df = df[
        [
            "Scene",
            "Baseline Time (ms)",
            "FL-GNN Time (ms)",
            "Speedup",
        ]
    ]

    csv_path = os.path.join(TABLE_DIR, "table_runtime_comparison.csv")
    md_path = os.path.join(TABLE_DIR, "table_runtime_comparison.md")
    tex_path = os.path.join(TABLE_DIR, "table_runtime_comparison.tex")

    visible_df.to_csv(csv_path, index=False)

    with open(md_path, "w") as f:
        f.write(visible_df.to_markdown(index=False))

    latex = visible_df.to_latex(
        index=False,
        escape=False,
        caption="Runtime comparison between Baseline and FL-GNN",
        label="tab:runtime_comparison",
        column_format="lccc",
    )

    with open(tex_path, "w") as f:
        f.write(latex)

    print("\n========== Runtime Table ==========\n")
    print(visible_df.to_string(index=False))

    print("\nSaved table:")
    print(csv_path)
    print(md_path)
    print(tex_path)


def add_value_labels(ax, bars, values, nd=3):
    for bar, value in zip(bars, values):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h,
            f"{float(value):.{nd}f}",
            ha="center",
            va="bottom",
            fontsize=VALUE_SIZE,
        )


def plot_runtime(df):
    labels = df["Scene"].tolist()
    baseline = df["_baseline_mean"].tolist()
    flgnn = df["_flgnn_mean"].tolist()

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(9, 6))

    bars1 = ax.bar(
        x - BAR_WIDTH / 2,
        baseline,
        BAR_WIDTH,
        label="Baseline",
    )

    bars2 = ax.bar(
        x + BAR_WIDTH / 2,
        flgnn,
        BAR_WIDTH,
        label="FL-GNN",
    )

    add_value_labels(ax, bars1, baseline, nd=3)
    add_value_labels(ax, bars2, flgnn, nd=3)

    ax.set_title("Runtime Comparison: Baseline vs FL-GNN", fontsize=TITLE_SIZE)
    ax.set_xlabel("Scenario", fontsize=LABEL_SIZE)
    ax.set_ylabel("Runtime (ms)", fontsize=LABEL_SIZE)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=TICK_SIZE)
    ax.tick_params(axis="y", labelsize=TICK_SIZE)

    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(fontsize=LEGEND_SIZE)

    ymax = max(max(baseline), max(flgnn))
    ax.set_ylim(0, ymax * 1.25)

    fig.tight_layout()

    out = os.path.join(FIG_DIR, "fig_runtime_baseline_vs_flgnn.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved figure: {out}")


def plot_speedup(df):
    labels = df["Scene"].tolist()
    speedup = df["_speedup"].tolist()

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8, 6))

    bars = ax.bar(
        x,
        speedup,
        BAR_WIDTH,
        label="Speedup",
    )

    add_value_labels(ax, bars, speedup, nd=2)

    ax.set_title("FL-GNN Speedup", fontsize=TITLE_SIZE)
    ax.set_xlabel("Scenario", fontsize=LABEL_SIZE)
    ax.set_ylabel("Speedup", fontsize=LABEL_SIZE)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=TICK_SIZE)
    ax.tick_params(axis="y", labelsize=TICK_SIZE)

    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(fontsize=LEGEND_SIZE)

    ymax = max(speedup)
    ax.set_ylim(0, ymax * 1.25)

    fig.tight_layout()

    out = os.path.join(FIG_DIR, "fig_runtime_speedup.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved figure: {out}")


def main():
    rows = []

    for item in FILES:
        d = load_json(item["file"])
        if d is None:
            continue
        rows.append(build_row(item, d))

    if len(rows) == 0:
        raise RuntimeError(
            "No runtime json found. Please check:\n"
            "./results/eval/runtime_static_priority_power.json\n"
            "./results/eval/runtime_traj_priority_power.json"
        )

    df = pd.DataFrame(rows)

    save_table(df)
    plot_runtime(df)
    plot_speedup(df)


if __name__ == "__main__":
    main()
