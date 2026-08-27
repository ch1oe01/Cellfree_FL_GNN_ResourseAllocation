import os
import json
import math
import pandas as pd


EVAL_DIR = "./results/eval"
OUT_DIR = "./results/thesis_tables"
os.makedirs(OUT_DIR, exist_ok=True)


FILES = [
    {
        "scenario": "Static",
        "file": "static_val_priority_power_summary.json",
    },
    {
        "scenario": "Trajectory",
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


def build_row(scenario, d):
    baseline_sr_mean = pick(d, "baseline_sr_mean", "teacher_sr_mean")
    baseline_sr_std = pick(d, "baseline_sr_std", "teacher_sr_std")

    return {
        "場景": scenario,
        "Baseline 系統總和速率": fmt_pm(baseline_sr_mean, baseline_sr_std, nd=3),
        "FL-GNN 系統總和速率": fmt_pm(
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


def save_latex(df, path):
    latex = df.to_latex(
        index=False,
        escape=False,
        caption="Baseline 與 FL-GNN 主要效能比較",
        label="tab:main_performance",
        column_format="lccc",
    )

    with open(path, "w") as f:
        f.write(latex)


def main():
    rows = []

    for item in FILES:
        d = load_json(item["file"])
        if d is None:
            continue
        rows.append(build_row(item["scenario"], d))

    if len(rows) == 0:
        raise RuntimeError("沒有找到可用的主要效能 summary.json。")

    df = pd.DataFrame(rows)

    csv_path = os.path.join(OUT_DIR, "table_main_performance_with_std.csv")
    md_path = os.path.join(OUT_DIR, "table_main_performance_with_std.md")
    tex_path = os.path.join(OUT_DIR, "table_main_performance_with_std.tex")

    df.to_csv(csv_path, index=False)

    with open(md_path, "w") as f:
        f.write(df.to_markdown(index=False))

    save_latex(df, tex_path)

    print(df.to_string(index=False))
    print("\nSaved:")
    print(csv_path)
    print(md_path)
    print(tex_path)


if __name__ == "__main__":
    main()
