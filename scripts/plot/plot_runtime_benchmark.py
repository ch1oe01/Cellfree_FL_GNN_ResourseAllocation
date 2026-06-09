# scripts/plot/plot_runtime_benchmark.py
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.titlesize": 20,
})


def ensure_dir(path: str):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)


def load_runtime_csv(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}")

    df = pd.read_csv(path)

    required = [
        "scenario",
        "method",
        "mean_ms",
        "median_ms",
        "p95_ms",
        "speedup_vs_baseline_mean",
    ]

    for c in required:
        if c not in df.columns:
            raise KeyError(f"Missing column: {c}. Current columns: {list(df.columns)}")

    # 若同一個 scenario/method 被重複 append，保留最後一次
    df = df.drop_duplicates(subset=["scenario", "method"], keep="last")

    return df


def get_scenarios(df):
    """
    固定顯示順序：Static -> Trajectory
    其餘未預期場景再接在後面
    """
    preferred = ["Static", "Trajectory"]
    existing = list(df["scenario"].drop_duplicates())

    ordered = [s for s in preferred if s in existing]
    ordered += [s for s in existing if s not in ordered]
    return ordered


def plot_runtime_mean(df, out_path):
    scenarios = get_scenarios(df)
    methods = ["Baseline", "FL-GNN"]

    x = np.arange(len(scenarios))
    width = 0.18   # 比原本更瘦一點

    fig, ax = plt.subplots(figsize=(8.8, 5.8))

    all_vals = []

    for idx, method in enumerate(methods):
        vals = []

        for scenario in scenarios:
            sub = df[(df["scenario"] == scenario) & (df["method"] == method)]

            if len(sub) == 0:
                vals.append(np.nan)
            else:
                vals.append(float(sub.iloc[0]["mean_ms"]))

        all_vals.extend([v for v in vals if np.isfinite(v)])

        offset = (idx - 0.5) * width

        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=method,
        )

        # 長條上的數字加大
        for bar, yi in zip(bars, vals):
            if np.isfinite(yi):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    yi + 0.8,
                    f"{yi:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=14,   # 放大數字
                    fontweight="medium",
                )

    ymax = max(all_vals) if len(all_vals) > 0 else 1.0
    ax.set_ylim(0, ymax * 1.15)

    ax.set_xlabel("Scenario")
    ax.set_ylabel("Mean runtime per sample (ms)")
    ax.set_title("Average Runtime per Sample")
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True)

    ensure_dir(out_path)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)

    print(f"Saved runtime mean figure to: {out_path}")


def plot_runtime_detail(df, out_path):
    """
    畫 mean / median / p95 三種時間指標
    """
    # 依場景順序重排
    scenario_order = get_scenarios(df)

    rows = []
    for s in scenario_order:
        sub = df[df["scenario"] == s]
        # Baseline 先，FL-GNN 後
        for m in ["Baseline", "FL-GNN"]:
            sub2 = sub[sub["method"] == m]
            if len(sub2) > 0:
                rows.append(sub2.iloc[0])

    labels = []
    mean_vals = []
    median_vals = []
    p95_vals = []

    for row in rows:
        labels.append(f"{row['scenario']}\n{row['method']}")
        mean_vals.append(float(row["mean_ms"]))
        median_vals.append(float(row["median_ms"]))
        p95_vals.append(float(row["p95_ms"]))

    x = np.arange(len(labels))
    width = 0.18   # 稍微瘦一點

    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    ax.bar(x - width, mean_vals, width, label="Mean")
    ax.bar(x,         median_vals, width, label="Median")
    ax.bar(x + width, p95_vals, width, label="P95")

    ax.set_xlabel("Method")
    ax.set_ylabel("Runtime per sample (ms)")
    ax.set_title("Runtime Statistics")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True)

    ensure_dir(out_path)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)

    print(f"Saved runtime detail figure to: {out_path}")


def plot_speedup(df, out_path):
    """
    只畫 FL-GNN 相對 Baseline 的 mean speedup
    """
    sub = df[df["method"] == "FL-GNN"].copy()

    if len(sub) == 0:
        print("[WARN] No FL-GNN rows found. Skip speedup plot.")
        return

    scenario_order = get_scenarios(sub)

    sub = pd.concat(
        [sub[sub["scenario"] == s] for s in scenario_order],
        ignore_index=True
    )

    scenarios = sub["scenario"].tolist()
    speedups = sub["speedup_vs_baseline_mean"].astype(float).tolist()

    x = np.arange(len(scenarios))

    fig, ax = plt.subplots(figsize=(8.8, 5.8))

    bars = ax.bar(x, speedups, width=0.28)  # 稍微瘦一點

    for bar, yi in zip(bars, speedups):
        if np.isfinite(yi):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                yi + 0.08,
                f"{yi:.2f}x",
                ha="center",
                va="bottom",
                fontsize=14,   # 放大數字
                fontweight="medium",
            )

    ax.axhline(1.0, linestyle="--", linewidth=1.2, label="Baseline = 1x")

    ax.set_xlabel("Scenario")
    ax.set_ylabel("Speedup over Baseline")
    ax.set_title("FL-GNN Runtime Speedup")
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True)

    ensure_dir(out_path)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)

    print(f"Saved speedup figure to: {out_path}")


def save_clean_table(df, out_csv):
    ensure_dir(out_csv)

    cols = [
        "scenario",
        "method",
        "n_samples",
        "mean_ms",
        "median_ms",
        "p95_ms",
        "std_ms",
        "speedup_vs_baseline_mean",
        "device",
        "description",
    ]

    cols = [c for c in cols if c in df.columns]

    # 依順序整理
    rows = []
    scenario_order = get_scenarios(df)
    for s in scenario_order:
        sub = df[df["scenario"] == s]
        for m in ["Baseline", "FL-GNN"]:
            sub2 = sub[sub["method"] == m]
            if len(sub2) > 0:
                rows.append(sub2.iloc[0])

    out = pd.DataFrame(rows)[cols].copy()

    for c in ["mean_ms", "median_ms", "p95_ms", "std_ms", "speedup_vs_baseline_mean"]:
        if c in out.columns:
            out[c] = out[c].astype(float).round(4)

    out.to_csv(out_csv, index=False)

    print(f"Saved clean runtime table to: {out_csv}")
    print(out.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--csv",
        type=str,
        default="./results/fft1024/runtime_benchmark.csv",
    )

    ap.add_argument(
        "--out_mean",
        type=str,
        default="./results/fft1024/figures/runtime_mean_comparison.png",
    )

    ap.add_argument(
        "--out_detail",
        type=str,
        default="./results/fft1024/figures/runtime_statistics.png",
    )

    ap.add_argument(
        "--out_speedup",
        type=str,
        default="./results/fft1024/figures/runtime_speedup.png",
    )

    ap.add_argument(
        "--out_table",
        type=str,
        default="./results/fft1024/tables/runtime_benchmark_clean.csv",
    )

    args = ap.parse_args()

    df = load_runtime_csv(args.csv)

    print("========== Runtime CSV ==========")
    print(df.to_string(index=False))

    plot_runtime_mean(df, args.out_mean)
    plot_runtime_detail(df, args.out_detail)
    plot_speedup(df, args.out_speedup)
    save_clean_table(df, args.out_table)


if __name__ == "__main__":
    main()