# scripts/table/make_generalization_600_table.py
import os
import glob
import pandas as pd


OUT_DIR = "./results/fft1024_generalize/tables"


def ensure_dir(path: str):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)


def read_last_row(path: str):
    if not os.path.exists(path):
        print(f"[WARN] Missing file: {path}")
        return None

    df = pd.read_csv(path)

    if len(df) == 0:
        print(f"[WARN] Empty CSV: {path}")
        return None

    return df.iloc[-1]


def weighted_merge_part_csv(pattern: str, split_mode: str):
    """
    合併 trajectory part CSV。
    使用 n_samples 作為權重。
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
        print(f"[WARN] No valid rows in files: {pattern}")
        return None

    all_df = pd.DataFrame(rows)

    if "n_samples" not in all_df.columns:
        print(f"[WARN] n_samples not found, use last row only: {pattern}")
        return all_df.iloc[-1]

    weights = all_df["n_samples"].astype(float)

    out = {
        "split_mode": split_mode,
        "n_parts": len(files),
        "n_samples": int(weights.sum()),
    }

    skip_cols = {
        "split_mode",
        "n_parts",
        "n_samples",
        "dataset",
        "model_name",
        "model_type",
        "test_data",
        "model_path",
        "sr_power_mode",
        "source_file",
    }

    for col in all_df.columns:
        if col in skip_cols:
            continue

        try:
            vals = all_df[col].astype(float)
            out[col] = float((vals * weights).sum() / weights.sum())
        except Exception:
            pass

    # 統一重新計算 SR Ratio
    try:
        out["sr_ratio"] = out["gnn_sr_mean"] / out["teacher_sr_mean"]
    except Exception:
        pass

    return pd.Series(out)


def build_traj600_summary_if_needed():
    """
    若 traj600_eval_summary_all_models.csv 不存在，
    則自動從 traj600_eval_*_part*.csv 合併產生。
    """
    summary_path = "./results/fft1024_generalize/traj600_eval_summary_all_models.csv"

    if os.path.exists(summary_path):
        return summary_path

    print("[INFO] Trajectory summary not found. Building from part CSV files...")

    groups = {
        "iid": "./results/fft1024_generalize/traj600_eval_iid_part*.csv",
        "noniid_beta": "./results/fft1024_generalize/traj600_eval_noniid_beta_part*.csv",
        "noniid_priority": "./results/fft1024_generalize/traj600_eval_noniid_priority_part*.csv",
    }

    summary_rows = []

    for split_mode, pattern in groups.items():
        row = weighted_merge_part_csv(pattern, split_mode)
        if row is not None:
            summary_rows.append(row)

    if not summary_rows:
        print("[WARN] No trajectory part files found. Cannot build summary.")
        return summary_path

    summary = pd.DataFrame(summary_rows)

    ensure_dir(summary_path)
    summary.to_csv(summary_path, index=False)

    print(f"[INFO] Saved trajectory summary: {summary_path}")

    return summary_path


def read_traj_summary_row(split_mode: str):
    summary_path = build_traj600_summary_if_needed()

    if not os.path.exists(summary_path):
        print(f"[WARN] Missing trajectory summary: {summary_path}")
        return None

    df = pd.read_csv(summary_path)

    if "split_mode" not in df.columns:
        print(f"[WARN] split_mode column not found in: {summary_path}")
        return None

    sub = df[df["split_mode"] == split_mode]

    if len(sub) == 0:
        print(f"[WARN] split_mode={split_mode} not found in: {summary_path}")
        return None

    return sub.iloc[-1]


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
    teacher_sr = get_float(row, "teacher_sr_mean")
    gnn_sr = get_float(row, "gnn_sr_mean")

    if teacher_sr is None or gnn_sr is None or teacher_sr <= 0:
        return None

    return gnn_sr / teacher_sr


def build_row(scenario, train_area, test_area, split_label, row):
    if row is None:
        return {
            "Scenario": scenario,
            "Train Area": train_area,
            "Test Area": test_area,
            "Split Mode": split_label,
            "Teacher SR": "—",
            "GNN SR": "—",
            "SR Ratio": "—",
            "Schedule Match": "—",
            "Power MAE (W)": "—",
        }

    teacher_sr = get_float(row, "teacher_sr_mean")
    gnn_sr = get_float(row, "gnn_sr_mean")
    sr_ratio = compute_sr_ratio(row)
    schedule_match = get_float(row, "schedule_match")
    power_mae = get_float(row, "power_mae_all")

    return {
        "Scenario": scenario,
        "Train Area": train_area,
        "Test Area": test_area,
        "Split Mode": split_label,
        "Teacher SR": fmt_num(teacher_sr, 3),
        "GNN SR": fmt_num(gnn_sr, 3),
        "SR Ratio": fmt_num(sr_ratio, 4),
        "Schedule Match": fmt_num(schedule_match, 4),
        "Power MAE (W)": fmt_num(power_mae, 5),
    }


def to_markdown_table(df: pd.DataFrame):
    headers = list(df.columns)
    lines = []

    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")

    return "\n".join(lines)


def save_table(df: pd.DataFrame, out_prefix: str):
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


def numeric_table(df: pd.DataFrame):
    out = df.copy()

    for col in ["Teacher SR", "GNN SR", "SR Ratio", "Schedule Match", "Power MAE (W)"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


def build_range_summary(main_table: pd.DataFrame):
    """
    建立 600x600 泛化穩定性 range summary。
    用來證明三種 split 在 600x600 下差距很小。
    """
    df = numeric_table(main_table)

    rows = []

    for scenario in ["Static", "Trajectory"]:
        sub = df[df["Scenario"] == scenario]

        row = {
            "Scenario": scenario,
            "GNN SR Range": "—",
            "SR Ratio Range": "—",
            "Schedule Match Range": "—",
            "Power MAE Range (W)": "—",
        }

        for col, digits, out_name in [
            ("GNN SR", 3, "GNN SR Range"),
            ("SR Ratio", 4, "SR Ratio Range"),
            ("Schedule Match", 4, "Schedule Match Range"),
            ("Power MAE (W)", 5, "Power MAE Range (W)"),
        ]:
            vals = sub[col].dropna()

            if len(vals) > 0:
                row[out_name] = fmt_num(float(vals.max() - vals.min()), digits)

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # =========================
    # Static 600x600 results
    # =========================
    static_iid = read_last_row(
        "./results/fft1024_generalize/static600_eval_iid.csv"
    )
    static_beta = read_last_row(
        "./results/fft1024_generalize/static600_eval_noniid_beta.csv"
    )
    static_priority = read_last_row(
        "./results/fft1024_generalize/static600_eval_noniid_priority.csv"
    )

    # =========================
    # Trajectory 600x600 results
    # =========================
    traj_iid = read_traj_summary_row("iid")
    traj_beta = read_traj_summary_row("noniid_beta")
    traj_priority = read_traj_summary_row("noniid_priority")

    rows = [
        build_row(
            scenario="Static",
            train_area="300×300",
            test_area="600×600",
            split_label="IID",
            row=static_iid,
        ),
        build_row(
            scenario="Static",
            train_area="300×300",
            test_area="600×600",
            split_label="Non-IID Beta",
            row=static_beta,
        ),
        build_row(
            scenario="Static",
            train_area="300×300",
            test_area="600×600",
            split_label="Non-IID Priority",
            row=static_priority,
        ),
        build_row(
            scenario="Trajectory",
            train_area="300×300",
            test_area="600×600",
            split_label="IID",
            row=traj_iid,
        ),
        build_row(
            scenario="Trajectory",
            train_area="300×300",
            test_area="600×600",
            split_label="Non-IID Beta",
            row=traj_beta,
        ),
        build_row(
            scenario="Trajectory",
            train_area="300×300",
            test_area="600×600",
            split_label="Non-IID Priority",
            row=traj_priority,
        ),
    ]

    main_table = pd.DataFrame(rows)

    range_table = build_range_summary(main_table)

    print("========== 600x600 Generalization Table ==========")
    print(to_markdown_table(main_table))
    print()

    save_table(
        main_table,
        os.path.join(OUT_DIR, "generalization_600_table"),
    )

    print()
    print("========== 600x600 Generalization Range Summary ==========")
    print(to_markdown_table(range_table))
    print()

    save_table(
        range_table,
        os.path.join(OUT_DIR, "generalization_600_range_summary"),
    )


if __name__ == "__main__":
    main()