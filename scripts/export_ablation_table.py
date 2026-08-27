import os
import json
import math
import pandas as pd


EVAL_DIR = "./results/eval"
OUT_DIR = "./results/thesis_tables"
os.makedirs(OUT_DIR, exist_ok=True)


FILES = [
    {
        "scene": "Static",
        "method": "Priority-only FL-GNN",
        "file": "static_val_priority_only_summary.json",
    },
    {
        "scene": "Static",
        "method": "完整 FL-GNN",
        "file": "static_val_priority_power_summary.json",
    },
    {
        "scene": "Trajectory",
        "method": "Priority-only FL-GNN",
        "file": "traj_val_priority_only_summary.json",
    },
    {
        "scene": "Trajectory",
        "method": "完整 FL-GNN",
        "file": "traj_val_priority_power_summary.json",
    },
]


def load_json(filename):
    path = os.path.join(EVAL_DIR, filename)
    if not os.path.exists(path):
        print(f"[SKIP] 找不到檔案：{path}")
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


def build_row(item, d):
    baseline_mean = pick(d, "baseline_sr_mean", "teacher_sr_mean")
    baseline_std = pick(d, "baseline_sr_std", "teacher_sr_std")

    return {
        "場景": item["scene"],
        "方法": item["method"],
        "Baseline 系統總和速率": fmt_pm(baseline_mean, baseline_std, nd=3),
        "模型系統總和速率": fmt_pm(
            pick(d, "gnn_sr_mean"),
            pick(d, "gnn_sr_std"),
            nd=3,
        ),
        "SR Ratio": fmt_pm(
            pick(d, "sr_ratio_mean"),
            pick(d, "sr_ratio_std"),
            nd=4,
        ),
    }


def save_table(df):
    csv_path = os.path.join(OUT_DIR, "table_ablation_with_std.csv")
    md_path = os.path.join(OUT_DIR, "table_ablation_with_std.md")
    tex_path = os.path.join(OUT_DIR, "table_ablation_with_std.tex")

    df.to_csv(csv_path, index=False)

    with open(md_path, "w") as f:
        f.write(df.to_markdown(index=False))

    latex = df.to_latex(
        index=False,
        escape=False,
        caption="消融實驗效能比較",
        label="tab:ablation",
        column_format="llccc",
    )

    with open(tex_path, "w") as f:
        f.write(latex)

    print("\n========== 消融實驗效能比較表 ==========\n")
    print(df.to_string(index=False))

    print("\nSaved:")
    print(csv_path)
    print(md_path)
    print(tex_path)


def main():
    rows = []

    for item in FILES:
        d = load_json(item["file"])
        if d is None:
            continue

        rows.append(build_row(item, d))

    if len(rows) == 0:
        raise RuntimeError("沒有找到任何消融實驗 summary.json，請先完成 Priority-only 與完整 FL-GNN 的評估。")

    df = pd.DataFrame(rows)
    save_table(df)


if __name__ == "__main__":
    main()
