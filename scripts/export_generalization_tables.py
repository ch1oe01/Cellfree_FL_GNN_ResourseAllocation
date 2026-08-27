import os
import json
import math
import pandas as pd


EVAL_DIR = "./results/eval"
OUT_DIR = "./results/thesis_tables"
os.makedirs(OUT_DIR, exist_ok=True)


STATIC_FILES = [
    {
        "scenario": "300×300",
        "file": "static_val_priority_power_summary.json",
    },
    {
        "scenario": "600×600",
        "file": "static_gen600_priority_power_summary.json",
    },
    {
        "scenario": "AP32",
        "file": "static_ap32_priority_power_summary.json",
    },
    {
        "scenario": "UE60",
        "file": "static_ue60_priority_power_summary.json",
    },
    {
        "scenario": "AP32+UE60",
        "file": "static_ap32_ue60_priority_power_summary.json",
    },
]


TRAJ_FILES = [
    {
        "scenario": "300×300",
        "file": "traj_val_priority_power_summary.json",
    },
    {
        "scenario": "600×600",
        "file": "traj_gen600_priority_power_summary.json",
    },
    {
        "scenario": "AP32",
        "file": "traj_ap32_priority_power_summary.json",
    },
    {
        "scenario": "UE60",
        "file": "traj_ue60_priority_power_summary.json",
    },
    {
        "scenario": "AP32+UE60",
        "file": "traj_ap32_ue60_priority_power_summary.json",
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
        "測試場景": item["scenario"],
        "Baseline 系統總和速率": fmt_pm(baseline_mean, baseline_std, nd=3),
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


def save_table(df, name, caption, label):
    csv_path = os.path.join(OUT_DIR, name + ".csv")
    md_path = os.path.join(OUT_DIR, name + ".md")
    tex_path = os.path.join(OUT_DIR, name + ".tex")

    df.to_csv(csv_path, index=False)

    with open(md_path, "w") as f:
        f.write(df.to_markdown(index=False))

    latex = df.to_latex(
        index=False,
        escape=False,
        caption=caption,
        label=label,
        column_format="lccc",
    )

    with open(tex_path, "w") as f:
        f.write(latex)

    print("\n" + caption)
    print(df.to_string(index=False))

    print("\nSaved:")
    print(csv_path)
    print(md_path)
    print(tex_path)


def make_table(items):
    rows = []

    for item in items:
        d = load_json(item["file"])
        if d is None:
            continue
        rows.append(build_row(item, d))

    if len(rows) == 0:
        return None

    return pd.DataFrame(rows)


def main():
    static_df = make_table(STATIC_FILES)
    traj_df = make_table(TRAJ_FILES)

    if static_df is not None:
        save_table(
            static_df,
            "table_static_generalization_with_std",
            "Static 泛化測試效能比較",
            "tab:static_generalization",
        )

    if traj_df is not None:
        save_table(
            traj_df,
            "table_traj_generalization_with_std",
            "Trajectory 泛化測試效能比較",
            "tab:traj_generalization",
        )

    if static_df is None and traj_df is None:
        raise RuntimeError("沒有找到任何泛化測試 summary.json，請先完成泛化測試評估。")


if __name__ == "__main__":
    main()
