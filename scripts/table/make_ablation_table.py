# scripts/table/make_ablation_table.py
import os
import glob
import pandas as pd


def ensure_dir(path: str):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)


def read_first_row(path: str):
    if not os.path.exists(path):
        print(f"[WARN] Missing file: {path}")
        return None

    df = pd.read_csv(path)

    if len(df) == 0:
        print(f"[WARN] Empty CSV: {path}")
        return None

    return df.iloc[-1]


def weighted_merge_rows(files):
    """
    若 trajectory 沒有 summary 檔，則從 part*.csv 自動加權合併。
    """
    files = sorted(glob.glob(files))

    if not files:
        return None

    dfs = []
    for f in files:
        df = pd.read_csv(f)
        if len(df) > 0:
            dfs.append(df.iloc[-1].to_frame().T)

    if not dfs:
        return None

    df = pd.concat(dfs, ignore_index=True)

    if "n_samples" not in df.columns:
        return df.iloc[-1]

    weights = df["n_samples"].astype(float)
    row = {}

    row["n_samples"] = int(weights.sum())

    for col in df.columns:
        if col in ["n_samples", "dataset", "model_name", "model_type", "split_mode",
                   "test_data", "model_path", "sr_power_mode"]:
            continue

        try:
            values = df[col].astype(float)
            row[col] = float((values * weights).sum() / weights.sum())
        except Exception:
            pass

    return pd.Series(row)


def read_traj_priority_power():
    """
    優先讀 traj_eval_summary_all_models.csv 的 noniid_priority。
    如果沒有，則自動從 traj_eval_noniid_priority_part*.csv 合併。
    """
    summary_path = "./results/fft1024/traj_eval_summary_all_models.csv"

    if os.path.exists(summary_path):
        df = pd.read_csv(summary_path)

        if "split_mode" in df.columns:
            sub = df[df["split_mode"] == "noniid_priority"]
            if len(sub) > 0:
                return sub.iloc[-1]

    print("[WARN] Cannot read traj_eval_summary_all_models.csv, trying part files...")

    return weighted_merge_rows("./results/fft1024/traj_eval_noniid_priority_part*.csv")


def fmt_num(x, digits):
    try:
        if pd.isna(x):
            return "—"
        return f"{float(x):.{digits}f}"
    except Exception:
        return "—"


def build_row(
    scenario,
    method,
    power_mode,
    row,
    include_power_mae,
):
    if row is None:
        return {
            "Scenario": scenario,
            "Method": method,
            "Power Mode": power_mode,
            "Teacher SR": "—",
            "GNN SR": "—",
            "SR Ratio": "—",
            "Schedule Match": "—",
            "Power MAE": "—",
        }

    teacher_sr = row.get("teacher_sr_mean")
    gnn_sr = row.get("gnn_sr_mean")

    try:
        teacher_sr_f = float(teacher_sr)
        gnn_sr_f = float(gnn_sr)

        if teacher_sr_f > 0:
            sr_ratio = gnn_sr_f / teacher_sr_f
        else:
            sr_ratio = None
    except Exception:
        sr_ratio = None

    return {
        "Scenario": scenario,
        "Method": method,
        "Power Mode": power_mode,
        "Teacher SR": fmt_num(teacher_sr, 3),
        "GNN SR": fmt_num(gnn_sr, 3),
        "SR Ratio": fmt_num(sr_ratio, 4),
        "Schedule Match": fmt_num(row.get("schedule_match"), 4),
        "Power MAE": fmt_num(row.get("power_mae_all"), 5) if include_power_mae else "—",
    }


def to_markdown_table(df: pd.DataFrame):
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

    # =========================
    # Input CSV
    # =========================
    static_priority_only = read_first_row(
        "./results/fft1024/ablation_static_priority_only.csv"
    )

    traj_priority_only = read_first_row(
        "./results/fft1024/ablation_traj_priority_only_summary.csv"
    )

    static_priority_power = read_first_row(
        "./results/fft1024/static_eval_noniid_priority.csv"
    )

    traj_priority_power = read_traj_priority_power()

    # =========================
    # Build table
    # =========================
    rows = [
        build_row(
            scenario="Static",
            method="Priority-only GNN",
            power_mode="Fixed half power",
            row=static_priority_only,
            include_power_mae=False,
        ),
        build_row(
            scenario="Static",
            method="Priority-Power GNN",
            power_mode="Predicted power",
            row=static_priority_power,
            include_power_mae=True,
        ),
        build_row(
            scenario="Trajectory",
            method="Priority-only GNN",
            power_mode="Fixed half power",
            row=traj_priority_only,
            include_power_mae=False,
        ),
        build_row(
            scenario="Trajectory",
            method="Priority-Power GNN",
            power_mode="Predicted power",
            row=traj_priority_power,
            include_power_mae=True,
        ),
    ]

    table = pd.DataFrame(rows)

    # =========================
    # Save files
    # =========================
    out_csv = os.path.join(out_dir, "ablation_priority_vs_priority_power.csv")
    out_tsv = os.path.join(out_dir, "ablation_priority_vs_priority_power.tsv")
    out_md = os.path.join(out_dir, "ablation_priority_vs_priority_power.md")

    table.to_csv(out_csv, index=False)
    table.to_csv(out_tsv, index=False, sep="\t")

    with open(out_md, "w", encoding="utf-8") as f:
        f.write(to_markdown_table(table))

    print("========== Ablation Table ==========")
    print(to_markdown_table(table))
    print()
    print(f"Saved CSV     : {out_csv}")
    print(f"Saved TSV     : {out_tsv}")
    print(f"Saved Markdown: {out_md}")


if __name__ == "__main__":
    main()