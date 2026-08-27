import os
import json
import math
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


EVAL_DIR = "./results/eval"
FIG_DIR = "./results/thesis_figures"
TABLE_DIR = "./results/thesis_tables"

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)


def load_json(name):
    path = os.path.join(EVAL_DIR, name)
    if not os.path.exists(path):
        print(f"[SKIP] missing: {path}")
        return None
    with open(path, "r") as f:
        return json.load(f)


def pick(d, *keys):
    if d is None:
        return np.nan
    for k in keys:
        if k in d:
            return d[k]
    return np.nan


def fmt(x, nd=3):
    try:
        if x is None or math.isnan(float(x)):
            return ""
        return f"{float(x):.{nd}f}"
    except Exception:
        return ""


def fmt_pm(mean, std, nd=3):
    try:
        if mean is None or math.isnan(float(mean)):
            return ""
        if std is None or math.isnan(float(std)):
            return f"{float(mean):.{nd}f}"
        return f"{float(mean):.{nd}f} ± {float(std):.{nd}f}"
    except Exception:
        return ""


def save_table(df, name):
    csv_path = os.path.join(TABLE_DIR, name + ".csv")
    md_path = os.path.join(TABLE_DIR, name + ".md")

    df.to_csv(csv_path, index=False)

    with open(md_path, "w") as f:
        f.write(df.to_markdown(index=False))

    print(f"Saved table: {csv_path}")
    print(f"Saved table: {md_path}")


def save_fig(name):
    path = os.path.join(FIG_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {path}")


def bar_group(labels, series, ylabel, title, out_name, ylim=None):
    x = np.arange(len(labels))
    n = len(series)
    width = min(0.75 / max(n, 1), 0.35)

    plt.figure(figsize=(10, 6))

    for i, (name, values) in enumerate(series):
        offset = (i - (n - 1) / 2) * width
        bars = plt.bar(x + offset, values, width, label=name)
        for b in bars:
            h = b.get_height()
            if not np.isnan(h):
                plt.text(
                    b.get_x() + b.get_width() / 2,
                    h,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=11,
                )

    plt.ylabel(ylabel, fontsize=17)
    plt.title(title, fontsize=20)
    plt.xticks(x, labels, fontsize=14, rotation=15, ha="right")
    plt.yticks(fontsize=14)
    plt.grid(True, axis="y")
    plt.legend(fontsize=14)

    if ylim is not None:
        plt.ylim(*ylim)

    save_fig(out_name)


def eval_row(label, d):
    baseline_sr_mean = pick(d, "baseline_sr_mean", "teacher_sr_mean")
    baseline_sr_std = pick(d, "baseline_sr_std", "teacher_sr_std")

    return {
        "Scenario": label,
        "Baseline SR": fmt_pm(baseline_sr_mean, baseline_sr_std),
        "FL-GNN SR": fmt_pm(pick(d, "gnn_sr_mean"), pick(d, "gnn_sr_std")),
        "SR Ratio": fmt_pm(pick(d, "sr_ratio_mean"), pick(d, "sr_ratio_std")),
        "Schedule Match": fmt_pm(pick(d, "sched_user_match_mean"), pick(d, "sched_user_match_std")),
        "Power MAE": fmt_pm(
            pick(d, "power_mae_baseline_sched_mean", "power_mae_teacher_sched_mean"),
            pick(d, "power_mae_baseline_sched_std", "power_mae_teacher_sched_std"),
        ),
        "Priority Corr.": fmt_pm(pick(d, "priority_corr_mean"), pick(d, "priority_corr_std")),
        "Inference ms": fmt_pm(pick(d, "infer_ms_mean"), pick(d, "infer_ms_std")),
    }


def runtime_row(label, d):
    return {
        "Scenario": label,
        "Baseline ms": fmt_pm(pick(d, "baseline_ms_mean", "teacher_ms_mean"), pick(d, "baseline_ms_std", "teacher_ms_std")),
        "GNN inference ms": fmt_pm(pick(d, "gnn_infer_ms_mean"), pick(d, "gnn_infer_ms_std")),
        "GNN allocation ms": fmt_pm(pick(d, "gnn_alloc_ms_mean"), pick(d, "gnn_alloc_ms_std")),
        "Allocation speedup": fmt(pick(d, "speedup_alloc_vs_baseline", "speedup_alloc_vs_teacher")),
        "Inference speedup": fmt(pick(d, "speedup_infer_vs_baseline", "speedup_infer_vs_teacher")),
    }


def main_convergence():
    files = [
        ("./results/static_flgnn_tuned_partial_history.csv", "Static FL-GNN"),
        ("./results/traj_flgnn_tuned_partial_history.csv", "Trajectory FL-GNN"),
    ]

    plt.figure(figsize=(10, 6))
    plotted = 0

    for path, label in files:
        if not os.path.exists(path):
            print(f"[SKIP] missing history: {path}")
            continue

        df = pd.read_csv(path)

        x_col = "round" if "round" in df.columns else None
        y_col = None
        for c in ["val_loss", "global_loss", "train_loss", "avg_local_loss", "loss"]:
            if c in df.columns:
                y_col = c
                break

        if y_col is None:
            print(f"[SKIP] no loss column: {path}")
            continue

        x = df[x_col] if x_col else range(1, len(df) + 1)

        plt.plot(x, df[y_col], marker="o", linewidth=2.2, markersize=4.5, label=label)
        plotted += 1

    if plotted == 0:
        plt.close()
        return

    plt.xlabel("FL Round", fontsize=17)
    plt.ylabel("Loss", fontsize=17)
    plt.title("Main FL Training Convergence", fontsize=20)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.grid(True)
    plt.legend(fontsize=15)
    save_fig("fig_fl_main_convergence.png")


def main_performance():
    items = [
        ("Static validation", "static_val_priority_power_summary.json"),
        ("Trajectory validation", "traj_val_priority_power_summary.json"),
    ]

    data = []
    rows = []

    for label, file in items:
        d = load_json(file)
        if d is None:
            continue
        data.append((label.replace(" validation", ""), d))
        rows.append(eval_row(label, d))

    if not data:
        return

    save_table(pd.DataFrame(rows), "table_main_performance")

    labels = [x[0] for x in data]

    bar_group(
        labels,
        [
            ("Baseline", [pick(d, "baseline_sr_mean", "teacher_sr_mean") for _, d in data]),
            ("FL-GNN", [pick(d, "gnn_sr_mean") for _, d in data]),
        ],
        "System Sum-rate",
        "Baseline vs FL-GNN Sum-rate",
        "fig_main_baseline_vs_flgnn_sr.png",
    )

    bar_group(
        labels,
        [("SR Ratio", [pick(d, "sr_ratio_mean") for _, d in data])],
        "FL-GNN SR / Baseline SR",
        "Main SR Ratio Comparison",
        "fig_main_sr_ratio.png",
        ylim=(0, 1.1),
    )

    bar_group(
        labels,
        [("Schedule Match", [pick(d, "sched_user_match_mean") for _, d in data])],
        "User-level Schedule Match",
        "Main Schedule Match Comparison",
        "fig_main_schedule_match.png",
        ylim=(0, 1.1),
    )

    bar_group(
        labels,
        [("Power MAE", [pick(d, "power_mae_baseline_sched_mean", "power_mae_teacher_sched_mean") for _, d in data])],
        "Power MAE",
        "Main Power MAE Comparison",
        "fig_main_power_mae.png",
    )


def ablation():
    groups = [
        ("Static", "static_ablation", [
            ("Priority-only", "static_val_priority_only_summary.json"),
            ("FL-GNN", "static_val_priority_power_summary.json"),
        ]),
        ("Trajectory", "traj_ablation", [
            ("Priority-only", "traj_val_priority_only_summary.json"),
            ("FL-GNN", "traj_val_priority_power_summary.json"),
        ]),
    ]

    for title, prefix, items in groups:
        data = []
        rows = []

        for label, file in items:
            d = load_json(file)
            if d is None:
                continue
            data.append((label, d))
            rows.append(eval_row(label, d))

        if not data:
            continue

        save_table(pd.DataFrame(rows), f"table_{prefix}")

        labels = [x[0] for x in data]

        bar_group(
            labels,
            [("SR Ratio", [pick(d, "sr_ratio_mean") for _, d in data])],
            "GNN SR / Baseline SR",
            f"{title} Ablation - SR Ratio",
            f"fig_{prefix}_sr_ratio.png",
            ylim=(0, 1.1),
        )


def generalization():
    groups = [
        ("Static", "static_generalization", [
            ("300x300", "static_val_priority_power_summary.json"),
            ("600x600", "static_gen600_priority_power_summary.json"),
            ("AP32", "static_ap32_priority_power_summary.json"),
            ("UE60", "static_ue60_priority_power_summary.json"),
            ("AP32+UE60", "static_ap32_ue60_priority_power_summary.json"),
        ]),
        ("Trajectory", "traj_generalization", [
            ("300x300", "traj_val_priority_power_summary.json"),
            ("600x600", "traj_gen600_priority_power_summary.json"),
            ("AP32", "traj_ap32_priority_power_summary.json"),
            ("UE60", "traj_ue60_priority_power_summary.json"),
            ("AP32+UE60", "traj_ap32_ue60_priority_power_summary.json"),
        ]),
    ]

    for title, prefix, items in groups:
        data = []
        rows = []

        for label, file in items:
            d = load_json(file)
            if d is None:
                continue
            data.append((label, d))
            rows.append(eval_row(label, d))

        if not data:
            continue

        save_table(pd.DataFrame(rows), f"table_{prefix}")

        labels = [x[0] for x in data]

        bar_group(
            labels,
            [("SR Ratio", [pick(d, "sr_ratio_mean") for _, d in data])],
            "FL-GNN SR / Baseline SR",
            f"{title} Generalization - SR Ratio",
            f"fig_{prefix}_sr_ratio.png",
            ylim=(0, 1.1),
        )

        bar_group(
            labels,
            [
                ("Baseline", [pick(d, "baseline_sr_mean", "teacher_sr_mean") for _, d in data]),
                ("FL-GNN", [pick(d, "gnn_sr_mean") for _, d in data]),
            ],
            "System Sum-rate",
            f"{title} Generalization - Sum-rate",
            f"fig_{prefix}_sumrate.png",
        )


def runtime():
    items = [
        ("Static", "runtime_static_priority_power.json"),
        ("Trajectory", "runtime_traj_priority_power.json"),
    ]

    data = []
    rows = []

    for label, file in items:
        d = load_json(file)
        if d is None:
            continue
        data.append((label, d))
        rows.append(runtime_row(label, d))

    if not data:
        return

    save_table(pd.DataFrame(rows), "table_runtime")

    labels = [x[0] for x in data]

    bar_group(
        labels,
        [
            ("Baseline", [pick(d, "baseline_ms_mean", "teacher_ms_mean") for _, d in data]),
            ("FL-GNN allocation", [pick(d, "gnn_alloc_ms_mean") for _, d in data]),
        ],
        "Runtime (ms/sample)",
        "Runtime Comparison",
        "fig_runtime_baseline_vs_flgnn.png",
    )

    bar_group(
        labels,
        [("Allocation Speedup", [pick(d, "speedup_alloc_vs_baseline", "speedup_alloc_vs_teacher") for _, d in data])],
        "Speedup over Baseline",
        "FL-GNN Runtime Speedup",
        "fig_runtime_speedup.png",
    )


def recommended_list():
    rows = [
        ["4.1 主效能比較", "table_main_performance", "fig_main_baseline_vs_flgnn_sr.png / fig_main_sr_ratio.png"],
        ["4.2 FL 收斂分析", "fig_fl_main_convergence.png", "只放主線 FL-GNN"],
        ["4.3 消融實驗", "table_static_ablation / table_traj_ablation", "Priority-only vs FL-GNN 分開比較"],
        ["4.4 泛化測試", "table_static_generalization / table_traj_generalization", "600x600、AP32、UE60、AP32+UE60"],
        ["4.5 Runtime 分析", "table_runtime", "fig_runtime_baseline_vs_flgnn.png / fig_runtime_speedup.png"],
    ]
    df = pd.DataFrame(rows, columns=["論文章節", "圖表", "用途"])
    save_table(df, "table_recommended_figures")


def main():
    print("========== Making thesis figures and tables ==========")
    main_convergence()
    main_performance()
    ablation()
    generalization()
    runtime()
    recommended_list()
    print("Done.")
    print(f"Figures: {FIG_DIR}")
    print(f"Tables : {TABLE_DIR}")


if __name__ == "__main__":
    main()
