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
        "split_name": "隨機均勻切分",
        "split": "iid",
        "file": "static_iid_priority_power_summary.json",
    },
    {
        "scenario": "Static",
        "split_name": "通道條件非均勻切分",
        "split": "noniid_beta",
        "file": "static_noniid_beta_priority_power_summary.json",
    },
    {
        "scenario": "Static",
        "split_name": "優先權非均勻切分",
        "split": "noniid_priority",
        "file": "static_noniid_priority_priority_power_summary.json",
    },
    {
        "scenario": "Trajectory",
        "split_name": "資料區塊切分",
        "split": "parts",
        "file": "traj_parts_priority_power_summary.json",
    },
    {
        "scenario": "Trajectory",
        "split_name": "隨機均勻切分",
        "split": "iid",
        "file": "traj_iid_priority_power_summary.json",
    },
    {
        "scenario": "Trajectory",
        "split_name": "通道條件非均勻切分",
        "split": "noniid_beta",
        "file": "traj_noniid_beta_priority_power_summary.json",
    },
    {
        "scenario": "Trajectory",
        "split_name": "優先權非均勻切分",
        "split": "noniid_priority",
        "file": "traj_noniid_priority_priority_power_summary.json",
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
    baseline_sr_mean = pick(d, "baseline_sr_mean", "teacher_sr_mean")
    baseline_sr_std = pick(d, "baseline_sr_std", "teacher_sr_std")

    rb_match_mean = pick(
        d,
        "rb_assignment_match_mean",
        "sched_match_all_mean",
    )
    rb_match_std = pick(
        d,
        "rb_assignment_match_std",
        "sched_match_all_std",
    )

    power_mae_mean = pick(
        d,
        "power_mae_baseline_sched_mean",
        "power_mae_teacher_sched_mean",
        "power_mae_all_mean",
    )
    power_mae_std = pick(
        d,
        "power_mae_baseline_sched_std",
        "power_mae_teacher_sched_std",
        "power_mae_all_std",
    )

    return {
        "場景": item["scenario"],
        "切分方式": item["split_name"],
        "程式參數": item["split"],
        "Baseline 系統總和速率": fmt_pm(baseline_sr_mean, baseline_sr_std),
        "FL-GNN 系統總和速率": fmt_pm(
            pick(d, "gnn_sr_mean"),
            pick(d, "gnn_sr_std"),
        ),
        "SR Ratio": fmt_pm(
            pick(d, "sr_ratio_mean"),
            pick(d, "sr_ratio_std"),
            nd=4,
        ),
        "RB 分配一致率": fmt_pm(rb_match_mean, rb_match_std),
        "Power MAE": fmt_pm(power_mae_mean, power_mae_std),
    }


def save_latex(df, path):
    latex = df.to_latex(
        index=False,
        escape=False,
        caption="不同聯邦資料切分方式之效能比較",
        label="tab:fl_split_comparison",
        column_format="llllllll",
    )

    with open(path, "w") as f:
        f.write(latex)


def main():
    rows = []

    print("========== 讀取所有聯邦切分方式評估結果 ==========")

    for item in FILES:
        d = load_json(item["file"])
        if d is None:
            continue

        rows.append(build_row(item, d))
        print(f"[OK] {item['scenario']} | {item['split']} | {item['file']}")

    if len(rows) == 0:
        raise RuntimeError("沒有找到任何可用的 summary.json，請先完成評估。")

    df = pd.DataFrame(rows)

    csv_path = os.path.join(OUT_DIR, "table_all_fl_split_comparison_with_std.csv")
    md_path = os.path.join(OUT_DIR, "table_all_fl_split_comparison_with_std.md")
    tex_path = os.path.join(OUT_DIR, "table_all_fl_split_comparison_with_std.tex")

    df.to_csv(csv_path, index=False)

    with open(md_path, "w") as f:
        f.write(df.to_markdown(index=False))

    save_latex(df, tex_path)

    print("\n========== 不同聯邦切分方式比較表 ==========\n")
    print(df.to_string(index=False))

    print("\nSaved:")
    print(csv_path)
    print(md_path)
    print(tex_path)


if __name__ == "__main__":
    main()
