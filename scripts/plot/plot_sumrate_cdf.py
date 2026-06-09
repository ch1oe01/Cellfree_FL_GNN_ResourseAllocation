# scripts/plot/plot_sumrate_cdf.py
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "figure.titlesize": 18,
})


def ensure_dir(path: str):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)


def ecdf(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    values = np.sort(values)

    if len(values) == 0:
        raise ValueError("Empty values for CDF.")

    y = np.arange(1, len(values) + 1) / len(values)
    return values, y


def read_detail_csv(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = ["teacher_sr", "gnn_sr"]
    for c in required:
        if c not in df.columns:
            raise KeyError(
                f"{path} missing column '{c}'. "
                f"Current columns: {list(df.columns)}"
            )

    return df


def plot_cdf(files, labels, out_path, title):
    fig, ax = plt.subplots(figsize=(8.8, 5.8))

    # Baseline teacher 只需要畫一次
    first_df = read_detail_csv(files[0])
    x, y = ecdf(first_df["teacher_sr"].values)
    ax.plot(
        x,
        y,
        linewidth=2.5,
        linestyle="--",
        label="Baseline-1 teacher",
    )

    for path, label in zip(files, labels):
        df = read_detail_csv(path)

        x, y = ecdf(df["gnn_sr"].values)
        ax.plot(
            x,
            y,
            linewidth=2.3,
            label=label,
        )

    ax.set_xlabel("Sum-rate")
    ax.set_ylabel("CDF")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="lower right")
    ax.tick_params(axis="both", labelsize=13)

    ensure_dir(out_path)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)

    print(f"Saved CDF figure to: {out_path}")


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--files",
        nargs="+",
        required=True,
        help="Detail CSV files. Each must contain teacher_sr and gnn_sr.",
    )

    ap.add_argument(
        "--labels",
        nargs="+",
        required=True,
        help="Labels for GNN curves.",
    )

    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--title", type=str, default="Sum-rate CDF")

    args = ap.parse_args()

    if len(args.files) != len(args.labels):
        raise ValueError("--files and --labels must have the same length.")

    plot_cdf(
        files=args.files,
        labels=args.labels,
        out_path=args.out,
        title=args.title,
    )


if __name__ == "__main__":
    main()