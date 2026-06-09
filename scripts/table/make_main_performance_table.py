# scripts/table/make_main_performance_table.py
import os
import glob
import pandas as pd


def read_last_row(path):
    if not os.path.exists(path):
        print(f"[WARN] Missing file: {path}")
        return None

    df = pd.read_csv(path)

    if len(df) == 0:
        print(f"[WARN] Empty CSV: {path}")
        return None

    return df.iloc[-1]


def weighted_merge_rows(pattern):
    files = sorted(glob.glob(pattern))

    if not files:
        print(f"[WARN] No files matched: {pattern}")
        return None

    rows = []

    for f in files:
        df = pd.read_csv(f)
        if len(df) > 0:
            row = df.iloc[-1].copy()
            row["source_file"] = f
            rows.append(row)

    if not rows:
        return None

    df = pd.DataFrame(rows)

    if "n_samples" not in df.columns:
        return df.iloc[-1]

    weights = df["n_samples"].astype(float)
    out = {}

    out["n_samples"] = int(weights.sum())

    for col in df.columns:
        if col in [
            "n_samples",
            "dataset",
            "model_name",
            "model_type",
            "split_mode",
            "test_data",
            "model_path",
            "sr_power_mode",
            "source_file",
        ]:
            continue

        try:
            vals = df[col].astype(float)
            out[col] = float((vals * weights).sum() / weights.sum())
        except Exception:
            pass

    return pd.Series(out)


def read_traj_summary(split_mode):
    """
    優先讀 traj_eval_summary_all_models.csv。
    如果沒有該 summary，則從 part*.csv 自動加權合併。
    """
    summary_path = "./results/fft1024/traj_eval_summary_all_models.csv"

    if os.path.exists(summary_path):
        df = pd.read_csv(summary_path)

        if "split_mode" in df.columns:
            sub = df[df["split_mode"] == split_mode]
            if len(sub) > 0:
                return sub.iloc[-1]

    print(f"[WARN] Cannot read trajectory summary for {split_mode}, trying part files...")

    pattern_map = {
        "iid": "./results/fft1024/traj_eval_iid_part*.csv",
        "noniid_beta": "./results/fft1024/traj_eval_noniid_beta_part*.csv",
        "noniid_priority": "./results/fft1024/traj_eval_noniid_priority_part*.csv",
    }

    return weighted_merge_rows(pattern_map[split_mode])


def fmt_num(x, digits):
    try:
        if pd.isna(x):
            return "—"
        return f"{float(x):.{digits}f}"
    except Exception:
        return "—"


def build_row(scenario, split_label, row):
    if row is None:
        return {
            "Scenario": scenario,
            "Split Mode": split_label,
            "Teacher SR": "—",
            "GNN SR": "—",
            "SR Ratio": "—",
        }

    teacher_sr = row.get("teacher_sr_mean")
    gnn_sr = row.get("gnn_sr_mean")

    try:
        sr_ratio = float(gnn_sr) / float(teacher_sr)
    except Exception:
        sr_ratio = None

    return {
        "Scenario": scenario,
        "Split Mode": split_label,
        "Teacher SR": fmt_num(teacher_sr, 3),
        "GNN SR": fmt_num(gnn_sr, 3),
        "SR Ratio": fmt_num(sr_ratio, 4),
    }


def to_markdown_table(df):
    headers = list(df.columns)
    lines = []

    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")

    return "\n".join(lines)


def main():
    out_dir = "./results/fft1024/tables"
    os.makedirs(out_dir, exist_ok=True)

    # Static rows
    static_iid = read_last_row("./results/fft1024/static_eval_iid.csv")
    static_beta = read_last_row("./results/fft1024/static_eval_noniid_beta.csv")
    static_priority = read_last_row("./results/fft1024/static_eval_noniid_priority.csv")

    # Trajectory rows
    traj_iid = read_traj_summary("iid")
    traj_beta = read_traj_summary("noniid_beta")
    traj_priority = read_traj_summary("noniid_priority")

    rows = [
        build_row("Static", "IID", static_iid),
        build_row("Static", "Non-IID Beta", static_beta),
        build_row("Static", "Non-IID Priority", static_priority),
        build_row("Trajectory", "IID", traj_iid),
        build_row("Trajectory", "Non-IID Beta", traj_beta),
        build_row("Trajectory", "Non-IID Priority", traj_priority),
    ]

    table = pd.DataFrame(rows)

    out_csv = os.path.join(out_dir, "main_performance_table.csv")
    out_tsv = os.path.join(out_dir, "main_performance_table.tsv")
    out_md = os.path.join(out_dir, "main_performance_table.md")

    table.to_csv(out_csv, index=False)
    table.to_csv(out_tsv, index=False, sep="\t")

    with open(out_md, "w", encoding="utf-8") as f:
        f.write(to_markdown_table(table))

    print("========== Main Performance Table ==========")
    print(to_markdown_table(table))
    print()
    print(f"Saved CSV     : {out_csv}")
    print(f"Saved TSV     : {out_tsv}")
    print(f"Saved Markdown: {out_md}")


if __name__ == "__main__":
    main()