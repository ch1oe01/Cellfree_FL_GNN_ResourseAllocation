# scripts/plot/plot_fl_convergence.py
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 論文圖字體設定
# ============================================================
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


def read_history_csv(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"History CSV not found: {path}")

    df = pd.read_csv(path)

    if "round" not in df.columns:
        raise KeyError(f"{path} missing required column: round")

    return df


def get_first_existing_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def filter_rounds(df, start_round=None, end_round=None):
    out = df.copy()

    if start_round is not None:
        out = out[out["round"] >= int(start_round)]

    if end_round is not None:
        out = out[out["round"] <= int(end_round)]

    return out.reset_index(drop=True)


def set_integer_round_ticks(ax, df_list):
    """
    讓 x 軸以 1 為單位顯示 FL round。
    """
    all_rounds = []

    for df in df_list:
        if len(df) > 0:
            all_rounds.extend(df["round"].astype(int).tolist())

    if len(all_rounds) == 0:
        return

    r_min = int(min(all_rounds))
    r_max = int(max(all_rounds))

    ax.set_xticks(np.arange(r_min, r_max + 1, 1))
    ax.set_xlim(r_min - 0.3, r_max + 0.3)


def plot_total_convergence(
    static_csv,
    traj_csv,
    out_path,
    start_round=1,
    end_round=None,
):
    """
    畫 Static 與 Trajectory 的 FL total loss 收斂曲線。

    Static history 可能包含：
      train_loss
      val_loss

    Trajectory history 可能包含：
      avg_local_loss
      global_loss
    """

    static_df = read_history_csv(static_csv)
    traj_df = read_history_csv(traj_csv)

    static_df = filter_rounds(static_df, start_round=start_round, end_round=end_round)
    traj_df = filter_rounds(traj_df, start_round=start_round, end_round=end_round)

    static_train_col = get_first_existing_column(
        static_df,
        ["train_loss", "avg_local_loss"],
    )
    static_val_col = get_first_existing_column(
        static_df,
        ["val_loss", "global_loss"],
    )

    traj_train_col = get_first_existing_column(
        traj_df,
        ["avg_local_loss", "train_loss"],
    )
    traj_val_col = get_first_existing_column(
        traj_df,
        ["global_loss", "val_loss"],
    )

    if static_train_col is None:
        raise KeyError("Static CSV missing local training loss column.")

    if traj_train_col is None:
        raise KeyError("Trajectory CSV missing local training loss column.")

    fig, ax = plt.subplots(figsize=(9.2, 5.8))

    # Static local training loss
    ax.plot(
        static_df["round"],
        static_df[static_train_col],
        marker="o",
        markersize=6,
        linewidth=2.2,
        label="Static local training loss",
    )

    # Static validation loss
    if static_val_col is not None:
        ax.plot(
            static_df["round"],
            static_df[static_val_col],
            marker="s",
            markersize=6,
            linewidth=2.2,
            linestyle="--",
            label="Static validation loss",
        )

    # Trajectory local training loss
    ax.plot(
        traj_df["round"],
        traj_df[traj_train_col],
        marker="^",
        markersize=6,
        linewidth=2.2,
        label="Trajectory local training loss",
    )

    # Trajectory global training loss
    if traj_val_col is not None:
        ax.plot(
            traj_df["round"],
            traj_df[traj_val_col],
            marker="D",
            markersize=5.5,
            linewidth=2.2,
            linestyle="--",
            label="Trajectory global training loss",
        )

    ax.set_xlabel("Federated learning round", fontsize=16)
    ax.set_ylabel("Loss", fontsize=16)

    if start_round is not None and int(start_round) > 1:
        ax.set_title(
            f"FL convergence curve from round {int(start_round)}",
            fontsize=18,
            pad=12,
        )
    else:
        ax.set_title("FL Training Convergence Curve", fontsize=18, pad=12)

    set_integer_round_ticks(ax, [static_df, traj_df])

    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper right")
    ax.tick_params(axis="both", labelsize=13)

    ensure_dir(out_path)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)

    print(f"Saved total convergence figure to: {out_path}")


def plot_component_convergence(
    static_csv,
    traj_csv,
    out_path,
    start_round=1,
    end_round=None,
):
    """
    畫 priority loss 與 power loss 的 component 收斂曲線。
    """

    static_df = read_history_csv(static_csv)
    traj_df = read_history_csv(traj_csv)

    static_df = filter_rounds(static_df, start_round=start_round, end_round=end_round)
    traj_df = filter_rounds(traj_df, start_round=start_round, end_round=end_round)

    static_priority_col = get_first_existing_column(
        static_df,
        ["train_priority_loss", "avg_local_priority_loss"],
    )
    static_power_col = get_first_existing_column(
        static_df,
        ["train_power_loss", "avg_local_power_loss"],
    )

    traj_priority_col = get_first_existing_column(
        traj_df,
        ["avg_local_priority_loss", "train_priority_loss"],
    )
    traj_power_col = get_first_existing_column(
        traj_df,
        ["avg_local_power_loss", "train_power_loss"],
    )

    fig, ax = plt.subplots(figsize=(9.2, 5.8))

    if static_priority_col is not None:
        ax.plot(
            static_df["round"],
            static_df[static_priority_col],
            marker="o",
            markersize=6,
            linewidth=2.2,
            label="Static priority loss",
        )

    if static_power_col is not None:
        ax.plot(
            static_df["round"],
            static_df[static_power_col],
            marker="s",
            markersize=6,
            linewidth=2.2,
            label="Static power loss",
        )

    if traj_priority_col is not None:
        ax.plot(
            traj_df["round"],
            traj_df[traj_priority_col],
            marker="^",
            markersize=6,
            linewidth=2.2,
            linestyle="--",
            label="Trajectory priority loss",
        )

    if traj_power_col is not None:
        ax.plot(
            traj_df["round"],
            traj_df[traj_power_col],
            marker="D",
            markersize=5.5,
            linewidth=2.2,
            linestyle="--",
            label="Trajectory power loss",
        )

    ax.set_xlabel("Federated learning round", fontsize=16)
    ax.set_ylabel("Loss", fontsize=16)

    if start_round is not None and int(start_round) > 1:
        ax.set_title(
            f"FL component loss convergence from round {int(start_round)}",
            fontsize=18,
            pad=12,
        )
    else:
        ax.set_title("FL component loss convergence", fontsize=18, pad=12)

    set_integer_round_ticks(ax, [static_df, traj_df])

    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper right")
    ax.tick_params(axis="both", labelsize=13)

    ensure_dir(out_path)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)

    print(f"Saved component convergence figure to: {out_path}")


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--static_csv", type=str, required=True)
    ap.add_argument("--traj_csv", type=str, required=True)

    ap.add_argument(
        "--out_total",
        type=str,
        default="./results/fft1024/figures/fl_convergence_total_loss.png",
    )

    ap.add_argument(
        "--out_components",
        type=str,
        default="./results/fft1024/figures/fl_convergence_component_loss.png",
    )

    ap.add_argument(
        "--plot_components",
        action="store_true",
        help="Also plot priority loss and power loss convergence.",
    )

    ap.add_argument(
        "--start_round",
        type=int,
        default=1,
        help="Start plotting from this FL round. Default: 1.",
    )

    ap.add_argument(
        "--end_round",
        type=int,
        default=None,
        help="End plotting at this FL round. Default: use all rounds.",
    )

    args = ap.parse_args()

    plot_total_convergence(
        static_csv=args.static_csv,
        traj_csv=args.traj_csv,
        out_path=args.out_total,
        start_round=args.start_round,
        end_round=args.end_round,
    )

    if args.plot_components:
        plot_component_convergence(
            static_csv=args.static_csv,
            traj_csv=args.traj_csv,
            out_path=args.out_components,
            start_round=args.start_round,
            end_round=args.end_round,
        )


if __name__ == "__main__":
    main()