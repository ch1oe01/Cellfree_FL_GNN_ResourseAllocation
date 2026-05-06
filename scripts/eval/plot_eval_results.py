import argparse
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def clean_model_family(model_name: str, model_type: str):
    name = str(model_name).lower()

    if "prioritypower" in name or model_type == "priority_power":
        return "PriorityPowerGNN"

    if "prioritygnn" in name or model_type == "priority":
        return "PriorityGNN"

    return str(model_type)


def clean_dataset_name(x):
    x = str(x).lower()

    if "traj" in x:
        return "Trajectory"

    if "static" in x:
        return "Static"

    return str(x)


def clean_split_name(x):
    x = str(x)

    mapping = {
        "iid": "IID",
        "noniid_beta": "Non-IID beta",
        "noniid_priority": "Non-IID priority",
        "parts": "Parts",
    }

    return mapping.get(x, x)


def add_clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["dataset_clean"] = df["dataset"].apply(clean_dataset_name)
    df["model_family"] = [
        clean_model_family(m, t)
        for m, t in zip(df["model_name"], df["model_type"])
    ]
    df["split_clean"] = df["split_mode"].apply(clean_split_name)

    df["experiment"] = (
        df["dataset_clean"]
        + " | "
        + df["model_family"]
        + " | "
        + df["split_clean"]
    )

    return df


def save_table_png(df: pd.DataFrame, out_path: str, title: str):
    """
    產生可以直接放簡報的 summary table 圖片。
    """
    show_cols = [
        "dataset_clean",
        "model_family",
        "split_clean",
        "priority_corr",
        "power_mae_sched",
        "teacher_sr_mean",
        "gnn_sr_mean",
        "sr_ratio",
    ]

    show_cols = [c for c in show_cols if c in df.columns]
    table_df = df[show_cols].copy()

    rename = {
        "dataset_clean": "Dataset",
        "model_family": "Model",
        "split_clean": "Split",
        "priority_corr": "Priority Corr",
        "power_mae_sched": "Power MAE",
        "teacher_sr_mean": "Teacher SR",
        "gnn_sr_mean": "GNN SR",
        "sr_ratio": "SR Ratio",
    }

    table_df = table_df.rename(columns=rename)

    for col in table_df.columns:
        if table_df[col].dtype.kind in "fc":
            if col == "SR Ratio":
                table_df[col] = table_df[col].map(lambda x: f"{x:.3f}")
            elif "SR" in col:
                table_df[col] = table_df[col].map(lambda x: f"{x:.2f}")
            elif "MAE" in col:
                table_df[col] = table_df[col].map(lambda x: f"{x:.4f}")
            else:
                table_df[col] = table_df[col].map(lambda x: f"{x:.4f}")

    fig_h = max(3.0, 0.45 * len(table_df) + 1.5)
    fig_w = 13.5

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    ax.set_title(title, fontsize=16, pad=16)

    table = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_sr_ratio_bar(df: pd.DataFrame, out_path: str):
    """
    SR Ratio 排名圖：最重要的一張。
    """
    d = df.dropna(subset=["sr_ratio"]).copy()
    d = d.sort_values("sr_ratio", ascending=True)

    fig_h = max(4.0, 0.45 * len(d))
    fig, ax = plt.subplots(figsize=(11, fig_h))

    ax.barh(d["experiment"], d["sr_ratio"])
    ax.axvline(1.0, linestyle="--", linewidth=1)

    ax.set_xlabel("SR Ratio = GNN Test SR / Teacher Test SR")
    ax.set_ylabel("Experiment")
    ax.set_title("Overall Performance Comparison by SR Ratio")

    for i, v in enumerate(d["sr_ratio"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_sr_mean_comparison(df: pd.DataFrame, out_path: str):
    """
    GNN SR vs Teacher SR 比較圖。
    """
    d = df.dropna(subset=["gnn_sr_mean", "teacher_sr_mean"]).copy()
    x = np.arange(len(d))
    width = 0.38

    fig_w = max(12, 0.75 * len(d))
    fig, ax = plt.subplots(figsize=(fig_w, 6))

    ax.bar(x - width / 2, d["teacher_sr_mean"], width, label="Teacher SR")
    ax.bar(x + width / 2, d["gnn_sr_mean"], width, label="GNN SR")

    ax.set_xticks(x)
    ax.set_xticklabels(d["experiment"], rotation=45, ha="right")
    ax.set_ylabel("Sum-rate")
    ax.set_title("Teacher SR vs GNN SR on Test Set")
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_priority_corr(df: pd.DataFrame, out_path: str):
    """
    Priority correlation 比較圖。
    """
    d = df.dropna(subset=["priority_corr"]).copy()
    d = d.sort_values("priority_corr", ascending=True)

    fig_h = max(4.0, 0.45 * len(d))
    fig, ax = plt.subplots(figsize=(11, fig_h))

    ax.barh(d["experiment"], d["priority_corr"])

    ax.set_xlabel("Priority Correlation")
    ax.set_ylabel("Experiment")
    ax.set_title("Priority Prediction Correlation")

    for i, v in enumerate(d["priority_corr"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_power_mae(df: pd.DataFrame, out_path: str):
    """
    PriorityPowerGNN 的功率誤差比較圖。
    PriorityGNN 沒有 power head，所以會自動略過 NaN。
    """
    if "power_mae_sched" not in df.columns:
        return

    d = df.dropna(subset=["power_mae_sched"]).copy()

    if len(d) == 0:
        return

    d = d.sort_values("power_mae_sched", ascending=False)

    fig_h = max(4.0, 0.45 * len(d))
    fig, ax = plt.subplots(figsize=(11, fig_h))

    ax.barh(d["experiment"], d["power_mae_sched"])

    ax.set_xlabel("Power MAE on Scheduled UEs")
    ax.set_ylabel("Experiment")
    ax.set_title("Power Prediction Error Comparison")

    for i, v in enumerate(d["power_mae_sched"]):
        ax.text(v + 0.0005, i, f"{v:.4f}", va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_split_mode_grouped(df: pd.DataFrame, out_path: str):
    """
    IID / Non-IID 分組比較圖。
    每個 dataset + model_family 一組，觀察 split mode 對 SR ratio 的影響。
    """
    d = df.dropna(subset=["sr_ratio"]).copy()

    pivot = d.pivot_table(
        index=["dataset_clean", "model_family"],
        columns="split_clean",
        values="sr_ratio",
        aggfunc="mean",
    )

    preferred_cols = ["IID", "Non-IID beta", "Non-IID priority", "Parts"]
    cols = [c for c in preferred_cols if c in pivot.columns]
    pivot = pivot[cols]

    x = np.arange(len(pivot.index))
    width = 0.8 / max(len(cols), 1)

    fig_w = max(10, 2.0 * len(pivot.index))
    fig, ax = plt.subplots(figsize=(fig_w, 6))

    for j, col in enumerate(cols):
        ax.bar(x + (j - (len(cols) - 1) / 2) * width, pivot[col], width, label=col)

    labels = [f"{idx[0]}\n{idx[1]}" for idx in pivot.index]
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("SR Ratio")
    ax.set_title("IID vs Non-IID Comparison")
    ax.axhline(1.0, linestyle="--", linewidth=1)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap_sr_ratio(df: pd.DataFrame, out_path: str):
    """
    SR Ratio heatmap：適合展示 Static / Traj × Model × Split 的總覽。
    """
    d = df.dropna(subset=["sr_ratio"]).copy()

    d["row"] = d["dataset_clean"] + " | " + d["model_family"]
    d["col"] = d["split_clean"]

    pivot = d.pivot_table(
        index="row",
        columns="col",
        values="sr_ratio",
        aggfunc="mean",
    )

    preferred_cols = ["IID", "Non-IID beta", "Non-IID priority", "Parts"]
    cols = [c for c in preferred_cols if c in pivot.columns]
    pivot = pivot[cols]

    values = pivot.values.astype(float)

    fig_w = max(7, 1.8 * len(pivot.columns))
    fig_h = max(4, 0.7 * len(pivot.index))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(values, aspect="auto")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))

    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
    ax.set_yticklabels(pivot.index)

    ax.set_title("SR Ratio Heatmap")
    fig.colorbar(im, ax=ax, label="SR Ratio")

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isfinite(values[i, j]):
                ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_markdown_report(df: pd.DataFrame, fig_dir: str, out_md: str):
    """
    產生 Notion / README 可貼上的 markdown 報告。
    """
    keep_cols = [
        "dataset_clean",
        "model_family",
        "split_clean",
        "priority_corr",
        "power_mae_sched",
        "teacher_sr_mean",
        "gnn_sr_mean",
        "sr_ratio",
    ]

    keep_cols = [c for c in keep_cols if c in df.columns]
    show = df[keep_cols].copy()

    show = show.rename(
        columns={
            "dataset_clean": "Dataset",
            "model_family": "Model",
            "split_clean": "Split",
            "priority_corr": "Priority Corr",
            "power_mae_sched": "Power MAE",
            "teacher_sr_mean": "Teacher SR",
            "gnn_sr_mean": "GNN SR",
            "sr_ratio": "SR Ratio",
        }
    )

    md = []
    md.append("# GNN + FL Evaluation Figures\n")
    md.append("## Summary Table\n")
    md.append(show.to_markdown(index=False))
    md.append("\n\n## Figures\n")

    figures = [
        ("SR Ratio Comparison", "01_sr_ratio_bar.png"),
        ("Teacher SR vs GNN SR", "02_teacher_vs_gnn_sr.png"),
        ("Priority Correlation", "03_priority_corr.png"),
        ("Power MAE", "04_power_mae.png"),
        ("IID vs Non-IID", "05_split_mode_grouped.png"),
        ("SR Ratio Heatmap", "06_sr_ratio_heatmap.png"),
        ("Presentation Table", "00_summary_table.png"),
    ]

    for title, fn in figures:
        md.append(f"### {title}\n")
        md.append(f"![{title}](figures/{fn})\n")

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"Saved markdown report to: {out_md}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="./cf_data/results/eval_results.csv")
    ap.add_argument("--out_dir", type=str, default="./cf_data/results/figures")
    ap.add_argument("--report_md", type=str, default="./cf_data/results/eval_report.md")
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    df = pd.read_csv(args.csv)
    df = add_clean_columns(df)

    if "sr_ratio" in df.columns:
        df = df.sort_values("sr_ratio", ascending=False)

    table_png = os.path.join(args.out_dir, "00_summary_table.png")
    sr_ratio_png = os.path.join(args.out_dir, "01_sr_ratio_bar.png")
    sr_mean_png = os.path.join(args.out_dir, "02_teacher_vs_gnn_sr.png")
    corr_png = os.path.join(args.out_dir, "03_priority_corr.png")
    power_png = os.path.join(args.out_dir, "04_power_mae.png")
    split_png = os.path.join(args.out_dir, "05_split_mode_grouped.png")
    heatmap_png = os.path.join(args.out_dir, "06_sr_ratio_heatmap.png")

    save_table_png(df, table_png, "GNN + FL Evaluation Summary")
    plot_sr_ratio_bar(df, sr_ratio_png)
    plot_sr_mean_comparison(df, sr_mean_png)
    plot_priority_corr(df, corr_png)
    plot_power_mae(df, power_png)
    plot_split_mode_grouped(df, split_png)
    plot_heatmap_sr_ratio(df, heatmap_png)

    save_markdown_report(df, args.out_dir, args.report_md)

    print("\nGenerated figures:")
    print(table_png)
    print(sr_ratio_png)
    print(sr_mean_png)
    print(corr_png)
    print(power_png)
    print(split_png)
    print(heatmap_png)


if __name__ == "__main__":
    main()