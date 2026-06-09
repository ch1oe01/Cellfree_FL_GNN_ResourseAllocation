# scripts/table/make_stability_table.py
import os
import glob
import pandas as pd


def ensure_dir(path: str):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)


def read_last_row(path: str):
    """
    讀取單一 CSV 的最後一列。
    因為你的 evaluator 會 append 結果，所以正式表格取最後一次結果。
    """
    if not os.path.exists(path):
        print(f"[WARN] Missing file: {path}")
        return None

    df = pd.read_csv(path)

    if len(df) == 0:
        print(f"[WARN] Empty CSV: {path}")
        return None

    return df.iloc[-1]


def weighted_merge_rows(pattern: str):
    """
    若 trajectory 沒有 summary 檔，則自動從 part*.csv 加權合併。
    權重使用 n_samples。
    """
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

    skip_cols = {
        "n_samples",
        "dataset",
        "model_name",
        "model_type",
        "split_mode",
        "test_data",
        "model_path",
        "sr_power_mode",
        "source_file",
    }

    for col in df.columns:
        if col in skip_cols:
            continue

        try:
            vals = df[col].astype(float)
            out[col] = float((vals * weights).sum() / weights.sum())
        except Exception:
            pass

    return pd.Series(out)


def read_traj_summary(split_mode: str):
    """
    優先讀 traj_eval_summary_all_models.csv。
    如果沒有該 summary，則從 traj_eval_*_part*.csv 自動加權合併。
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


def fmt_num(x, digits: int):
    try:
        if pd.isna(x):
            return "—"
        return f"{float(x):.{digits}f}"
    except Exception:
        return "—"


def get_float(row, key):
    if row is None:
        return None

    try:
        val = row.get(key)
        if pd.isna(val):
            return None
        return float(val)
    except Exception:
        return None


def compute_sr_ratio(row):
    """
    為避免 CSV 中 sr_ratio 因加權平均產生極小誤差，
    這裡統一重新計算：
        SR Ratio = GNN SR / Teacher SR
    """
    teacher_sr = get_float(row, "teacher_sr_mean")
    gnn_sr = get_float(row, "gnn_sr_mean")

    if teacher_sr is None or gnn_sr is None or teacher_sr <= 0:
        return None

    return gnn_sr / teacher_sr


def build_detail_row(scenario, split_label, row):
    """
    穩定性詳細表：
      Scenario, Split Mode, GNN SR, SR Ratio, Schedule Match, Power MAE
    """
    if row is None:
        return {
            "Scenario": scenario,
            "Split Mode": split_label,
            "GNN SR": "—",
            "SR Ratio": "—",
            "Schedule Match": "—",
            "Power MAE": "—",
        }

    gnn_sr = get_float(row, "gnn_sr_mean")
    sr_ratio = compute_sr_ratio(row)
    schedule_match = get_float(row, "schedule_match")
    power_mae = get_float(row, "power_mae_all")

    return {
        "Scenario": scenario,
        "Split Mode": split_label,
        "GNN SR": fmt_num(gnn_sr, 3),
        "SR Ratio": fmt_num(sr_ratio, 4),
        "Schedule Match": fmt_num(schedule_match, 4),
        "Power MAE": fmt_num(power_mae, 5),
    }


def numeric_detail_rows(rows):
    """
    把 detail rows 轉回數值，用於計算 range。
    """
    out = []

    for r in rows:
        item = {
            "Scenario": r["Scenario"],
            "Split Mode": r["Split Mode"],
        }

        for key in ["GNN SR", "SR Ratio", "Schedule Match", "Power MAE"]:
            try:
                item[key] = float(r[key])
            except Exception:
                item[key] = None

        out.append(item)

    return pd.DataFrame(out)


def build_range_summary(detail_rows):
    """
    穩定性摘要表：
      每個 Scenario 下，三種 split mode 的 max-min range。
    """
    df = numeric_detail_rows(detail_rows)

    summary_rows = []

    for scenario in ["Static", "Trajectory"]:
        sub = df[df["Scenario"] == scenario].copy()

        row = {
            "Scenario": scenario,
            "GNN SR Range": "—",
            "SR Ratio Range": "—",
            "Schedule Match Range": "—",
            "Power MAE Range": "—",
        }

        for col, digits in [
            ("GNN SR", 3),
            ("SR Ratio", 4),
            ("Schedule Match", 4),
            ("Power MAE", 5),
        ]:
            vals = sub[col].dropna().astype(float)

            if len(vals) > 0:
                range_val = float(vals.max() - vals.min())
                row[f"{col} Range"] = fmt_num(range_val, digits)

        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def to_markdown_table(df: pd.DataFrame):
    headers = list(df.columns)
    lines = []

    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")

    return "\n".join(lines)


def save_table(df, out_prefix):
    """
    同時輸出 CSV / TSV / Markdown。
    TSV 最適合貼到 Word 後轉成表格。
    """
    out_csv = out_prefix + ".csv"
    out_tsv = out_prefix + ".tsv"
    out_md = out_prefix + ".md"

    ensure_dir(out_csv)

    df.to_csv(out_csv, index=False)
    df.to_csv(out_tsv, index=False, sep="\t")

    with open(out_md, "w", encoding="utf-8") as f:
        f.write(to_markdown_table(df))

    print(f"Saved CSV     : {out_csv}")
    print(f"Saved TSV     : {out_tsv}")
    print(f"Saved Markdown: {out_md}")


def main():
    out_dir = "./results/fft1024/tables"
    os.makedirs(out_dir, exist_ok=True)

    # ============================================================
    # Static rows
    # ============================================================
    static_iid = read_last_row("./results/fft1024/static_eval_iid.csv")
    static_beta = read_last_row("./results/fft1024/static_eval_noniid_beta.csv")
    static_priority = read_last_row("./results/fft1024/static_eval_noniid_priority.csv")

    # ============================================================
    # Trajectory rows
    # ============================================================
    traj_iid = read_traj_summary("iid")
    traj_beta = read_traj_summary("noniid_beta")
    traj_priority = read_traj_summary("noniid_priority")

    # ============================================================
    # Build detail table
    # ============================================================
    detail_rows = [
        build_detail_row("Static", "IID", static_iid),
        build_detail_row("Static", "Non-IID Beta", static_beta),
        build_detail_row("Static", "Non-IID Priority", static_priority),
        build_detail_row("Trajectory", "IID", traj_iid),
        build_detail_row("Trajectory", "Non-IID Beta", traj_beta),
        build_detail_row("Trajectory", "Non-IID Priority", traj_priority),
    ]

    detail_table = pd.DataFrame(detail_rows)

    # ============================================================
    # Build range summary table
    # ============================================================
    range_table = build_range_summary(detail_rows)

    # ============================================================
    # Save
    # ============================================================
    print("========== Stability Detail Table ==========")
    print(to_markdown_table(detail_table))
    print()

    save_table(
        detail_table,
        os.path.join(out_dir, "stability_detail_table"),
    )

    print()
    print("========== Stability Range Summary ==========")
    print(to_markdown_table(range_table))
    print()

    save_table(
        range_table,
        os.path.join(out_dir, "stability_range_summary"),
    )


if __name__ == "__main__":
    main()