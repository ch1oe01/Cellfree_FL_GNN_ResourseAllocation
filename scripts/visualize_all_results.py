import os
import glob
import json
import re

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


EVAL_DIR = "./results/eval"
FIG_DIR = "./results/figures"


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def clean_label(path):
    name = os.path.basename(path)

    name = name.replace("_summary.json", "")
    name = name.replace(".json", "")
    name = name.replace(".csv", "")
    name = name.replace("_history", "")
    name = name.replace("priority_power", "PP")
    name = name.replace("priority_only", "P-only")
    name = name.replace("static_", "Static ")
    name = name.replace("traj_", "Traj ")
    name = name.replace("val_", "Val ")
    name = name.replace("gen600", "600x600")
    name = name.replace("ap32_ue60", "AP32 UE60")
    name = name.replace("ap32", "AP32")
    name = name.replace("ue60", "UE60")
    name = name.replace("_", " ")

    name = re.sub(r"\s+", " ", name).strip()
    return name


def save_fig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def numeric_cols(df, cols):
    out = []
    for c in cols:
        if c in df.columns:
            out.append(c)
    return out


def choose_x_col(df):
    for c in ["round", "epoch", "global_round"]:
        if c in df.columns:
            return c
    return None


def plot_history_one(csv_path):
    df = pd.read_csv(csv_path)
    label = clean_label(csv_path)
    x_col = choose_x_col(df)

    if x_col is None:
        x = np.arange(1, len(df) + 1)
        x_label = "Step"
    else:
        x = df[x_col]
        x_label = x_col.capitalize()

    base = os.path.basename(csv_path).replace(".csv", "")
    out_prefix = os.path.join(FIG_DIR, base)

    # ---------------------------
    # Loss convergence
    # ---------------------------
    loss_cols = [
        c for c in df.columns
        if "loss" in c.lower()
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    preferred_loss = [
        "train_loss",
        "val_loss",
        "global_loss",
        "avg_local_loss",
        "loss",
        "priority_loss",
        "power_loss",
        "idle_zero_loss",
        "sum_loss",
        "var_loss",
    ]

    ordered_loss = [c for c in preferred_loss if c in loss_cols]
    ordered_loss += [c for c in loss_cols if c not in ordered_loss]

    if len(ordered_loss) > 0:
        plt.figure(figsize=(9, 5))
        for c in ordered_loss:
            plt.plot(x, df[c], label=c)
        plt.xlabel(x_label)
        plt.ylabel("Loss")
        plt.title(f"Loss convergence - {label}")
        plt.grid(True)
        plt.legend()
        save_fig(out_prefix + "_loss.png")

    # ---------------------------
    # Priority correlation
    # ---------------------------
    corr_cols = [
        c for c in df.columns
        if "corr" in c.lower()
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    if len(corr_cols) > 0:
        plt.figure(figsize=(9, 5))
        for c in corr_cols:
            plt.plot(x, df[c], label=c)
        plt.xlabel(x_label)
        plt.ylabel("Correlation")
        plt.title(f"Priority correlation - {label}")
        plt.grid(True)
        plt.legend()
        save_fig(out_prefix + "_priority_corr.png")

    # ---------------------------
    # Power error
    # ---------------------------
    power_cols = [
        c for c in df.columns
        if (
            "power_mae" in c.lower()
            or "power_rmse" in c.lower()
            or "pwr_mae" in c.lower()
            or "pwr_rmse" in c.lower()
        )
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    if len(power_cols) > 0:
        plt.figure(figsize=(9, 5))
        for c in power_cols:
            plt.plot(x, df[c], label=c)
        plt.xlabel(x_label)
        plt.ylabel("Power error")
        plt.title(f"Power prediction error - {label}")
        plt.grid(True)
        plt.legend()
        save_fig(out_prefix + "_power_error.png")

    # ---------------------------
    # Schedule ratio
    # ---------------------------
    sched_cols = [
        c for c in df.columns
        if (
            "sched" in c.lower()
            or "scheduled" in c.lower()
        )
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    if len(sched_cols) > 0:
        plt.figure(figsize=(9, 5))
        for c in sched_cols:
            plt.plot(x, df[c], label=c)
        plt.xlabel(x_label)
        plt.ylabel("Ratio")
        plt.title(f"Scheduling ratio - {label}")
        plt.grid(True)
        plt.legend()
        save_fig(out_prefix + "_schedule_ratio.png")


def collect_history_csvs():
    files = sorted(glob.glob("./results/**/*history*.csv", recursive=True))
    files += sorted(glob.glob("./results/*history*.csv"))
    files = sorted(list(dict.fromkeys(files)))
    return files


def plot_combined_history(history_files):
    if len(history_files) == 0:
        return

    candidates = [
        "val_loss",
        "global_loss",
        "train_loss",
        "avg_local_loss",
        "loss",
    ]

    plt.figure(figsize=(10, 6))
    plotted = 0

    for path in history_files:
        df = pd.read_csv(path)
        x_col = choose_x_col(df)

        if x_col is None:
            x = np.arange(1, len(df) + 1)
        else:
            x = df[x_col]

        y_col = None
        for c in candidates:
            if c in df.columns:
                y_col = c
                break

        if y_col is None:
            continue

        plt.plot(x, df[y_col], label=f"{clean_label(path)} ({y_col})")
        plotted += 1

    if plotted > 0:
        plt.xlabel("Round / Epoch")
        plt.ylabel("Loss")
        plt.title("Combined training loss convergence")
        plt.grid(True)
        plt.legend(fontsize=8)
        save_fig(os.path.join(FIG_DIR, "combined_loss_convergence.png"))
    else:
        plt.close()


def load_summary_jsons():
    files = sorted(glob.glob(os.path.join(EVAL_DIR, "*_summary.json")))

    rows = []
    for path in files:
        if "runtime_" in os.path.basename(path):
            continue

        with open(path, "r") as f:
            d = json.load(f)

        row = {"scenario": clean_label(path), "path": path}
        row.update(d)
        rows.append(row)

    if len(rows) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    out_csv = os.path.join(EVAL_DIR, "eval_summary_table_visual.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")
    return df


def load_runtime_jsons():
    files = sorted(glob.glob(os.path.join(EVAL_DIR, "runtime_*.json")))

    rows = []
    for path in files:
        with open(path, "r") as f:
            d = json.load(f)

        row = {"scenario": clean_label(path), "path": path}
        row.update(d)
        rows.append(row)

    if len(rows) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    out_csv = os.path.join(EVAL_DIR, "runtime_summary_table_visual.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")
    return df


def sort_df_for_plot(df):
    if "scenario" not in df.columns:
        return df
    return df.sort_values("scenario").reset_index(drop=True)


def barh_single(df, col, title, xlabel, filename, suffix=None):
    if df.empty or col not in df.columns:
        return

    data = df[["scenario", col]].dropna()
    if data.empty:
        return

    data = sort_df_for_plot(data)

    plt.figure(figsize=(10, max(4, 0.45 * len(data))))
    plt.barh(data["scenario"], data[col])
    plt.xlabel(xlabel)
    plt.title(title)
    plt.grid(True, axis="x")

    if suffix is not None:
        for i, v in enumerate(data[col]):
            plt.text(v, i, f" {v:.3f}{suffix}", va="center")

    save_fig(os.path.join(FIG_DIR, filename))


def barh_group(df, cols, labels, title, xlabel, filename):
    if df.empty:
        return

    available = [c for c in cols if c in df.columns]
    if len(available) == 0:
        return

    data = df[["scenario"] + available].dropna(how="all", subset=available)
    if data.empty:
        return

    data = sort_df_for_plot(data)
    data = data.set_index("scenario")

    rename = {c: labels.get(c, c) for c in available}
    data = data.rename(columns=rename)

    ax = data.plot(kind="barh", figsize=(10, max(4, 0.45 * len(data))))
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(True, axis="x")

    save_fig(os.path.join(FIG_DIR, filename))


def plot_eval_summaries(df):
    if df.empty:
        print("No eval summary JSON found. Skip eval plots.")
        return

    barh_group(
        df,
        cols=["baseline_sr_mean", "gnn_sr_mean"],
        labels={
            "baseline_sr_mean": "Baseline SR",
            "gnn_sr_mean": "GNN SR",
        },
        title="Baseline vs GNN sum-rate",
        xlabel="System sum-rate",
        filename="eval_baseline_vs_gnn_sr.png",
    )

    barh_single(
        df,
        col="sr_ratio_mean",
        title="SR ratio across scenarios",
        xlabel="GNN SR / Baseline SR",
        filename="eval_sr_ratio.png",
    )

    barh_single(
        df,
        col="sched_user_match_mean",
        title="Schedule user match across scenarios",
        xlabel="User-level schedule match",
        filename="eval_schedule_user_match.png",
    )

    barh_single(
        df,
        col="sched_match_all_mean",
        title="Full schedule matrix match across scenarios",
        xlabel="Schedule matrix match",
        filename="eval_schedule_matrix_match.png",
    )

    barh_group(
        df,
        cols=[
            "power_mae_all_mean",
            "power_mae_baseline_sched_mean",
            "power_mae_pred_sched_mean",
        ],
        labels={
            "power_mae_all_mean": "Power MAE all",
            "power_mae_baseline_sched_mean": "Power MAE baseline scheduled",
            "power_mae_pred_sched_mean": "Power MAE predicted scheduled",
        },
        title="Power MAE across scenarios",
        xlabel="Power MAE",
        filename="eval_power_mae.png",
    )

    barh_single(
        df,
        col="priority_corr_mean",
        title="Priority correlation across scenarios",
        xlabel="Correlation",
        filename="eval_priority_corr.png",
    )

    barh_single(
        df,
        col="priority_mae_mean",
        title="Priority MAE across scenarios",
        xlabel="Priority MAE",
        filename="eval_priority_mae.png",
    )

    barh_group(
        df,
        cols=["baseline_sched_ratio_mean", "pred_sched_ratio_mean"],
        labels={
            "baseline_sched_ratio_mean": "Baseline scheduled ratio",
            "pred_sched_ratio_mean": "Predicted scheduled ratio",
        },
        title="Scheduled UE ratio across scenarios",
        xlabel="Scheduled UE ratio",
        filename="eval_scheduled_ratio.png",
    )

    barh_single(
        df,
        col="infer_ms_mean",
        title="Pure GNN inference runtime from final eval",
        xlabel="Inference time (ms/sample)",
        filename="eval_infer_ms.png",
    )


def plot_runtime_summaries(df):
    if df.empty:
        print("No runtime JSON found. Skip runtime plots.")
        return

    barh_group(
        df,
        cols=["baseline_ms_mean", "gnn_infer_ms_mean", "gnn_alloc_ms_mean"],
        labels={
            "baseline_ms_mean": "Baseline",
            "gnn_infer_ms_mean": "Pure GNN inference",
            "gnn_alloc_ms_mean": "GNN allocation",
        },
        title="Runtime comparison",
        xlabel="Runtime (ms/sample)",
        filename="runtime_ms_comparison.png",
    )

    barh_group(
        df,
        cols=["speedup_infer_vs_baseline", "speedup_alloc_vs_baseline"],
        labels={
            "speedup_infer_vs_baseline": "Pure inference speedup",
            "speedup_alloc_vs_baseline": "Allocation speedup",
        },
        title="Speedup over baseline baseline",
        xlabel="Speedup",
        filename="runtime_speedup.png",
    )


def main():
    ensure_dir(FIG_DIR)

    print("========== Plot training histories ==========")
    history_files = collect_history_csvs()
    print(f"History CSV files: {len(history_files)}")

    for path in history_files:
        print(f"Plot history: {path}")
        try:
            plot_history_one(path)
        except Exception as e:
            print(f"[WARN] failed to plot {path}: {e}")

    try:
        plot_combined_history(history_files)
    except Exception as e:
        print(f"[WARN] failed combined history plot: {e}")

    print("\n========== Plot eval summaries ==========")
    eval_df = load_summary_jsons()
    try:
        plot_eval_summaries(eval_df)
    except Exception as e:
        print(f"[WARN] failed eval summary plots: {e}")

    print("\n========== Plot runtime summaries ==========")
    runtime_df = load_runtime_jsons()
    try:
        plot_runtime_summaries(runtime_df)
    except Exception as e:
        print(f"[WARN] failed runtime plots: {e}")

    print("\n========== Done ==========")
    print(f"All figures are saved in: {FIG_DIR}")


if __name__ == "__main__":
    main()
