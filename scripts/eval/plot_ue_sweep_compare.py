import argparse
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Utilities
# ============================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def extract_u_from_row(row) -> int | None:
    """
    從 dataset / model_name / test_data / model_path 中抓 U 數量。

    支援：
      static_U20
      traj_U60
      Static-U80-PriorityPowerGNN-IID
      b1_U40_test...
      fl_static_U20...
      fl_traj_U80...
    """
    text = " ".join(
        [
            str(row.get("dataset", "")),
            str(row.get("model_name", "")),
            str(row.get("test_data", "")),
            str(row.get("model_path", "")),
        ]
    )

    patterns = [
        r"U(\d+)",
        r"_U(\d+)_",
        r"-U(\d+)-",
    ]

    for p in patterns:
        m = re.search(p, text)
        if m:
            return int(m.group(1))

    return None


def clean_scenario(x: str) -> str:
    x = str(x).lower()

    if "traj" in x or "trajectory" in x:
        return "Trajectory"

    if "static" in x:
        return "Static"

    return str(x)


def clean_model_family(model_type: str, model_name: str) -> str:
    mt = str(model_type).lower()
    mn = str(model_name).lower()

    if mt == "priority_power" or "prioritypower" in mn or "priority_power" in mn:
        return "PriorityPowerGNN"

    if mt == "priority" or "prioritygnn" in mn:
        return "PriorityGNN"

    return str(model_type)


def load_and_prepare(path: str, scenario: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    df["scenario"] = scenario
    df["U"] = df.apply(extract_u_from_row, axis=1)
    df = df.dropna(subset=["U"]).copy()
    df["U"] = df["U"].astype(int)

    df["Scenario"] = scenario
    df["Model"] = [
        clean_model_family(mt, mn)
        for mt, mn in zip(df["model_type"], df["model_name"])
    ]

    if "split_mode" in df.columns:
        df["Split"] = df["split_mode"].astype(str)
    else:
        df["Split"] = "unknown"

    df["Curve"] = df["Scenario"] + "-" + df["Model"]

    return df


def load_all(static_csv: str, traj_csv: str) -> pd.DataFrame:
    dfs = []

    if static_csv and os.path.exists(static_csv):
        dfs.append(load_and_prepare(static_csv, "Static"))
    else:
        print(f"[Warning] Static CSV not found: {static_csv}")

    if traj_csv and os.path.exists(traj_csv):
        dfs.append(load_and_prepare(traj_csv, "Trajectory"))
    else:
        print(f"[Warning] Trajectory CSV not found: {traj_csv}")

    if len(dfs) == 0:
        raise FileNotFoundError("No valid sweep CSV found.")

    df = pd.concat(dfs, ignore_index=True)

    return df


def save_summary(df: pd.DataFrame, out_path: str):
    keep_cols = [
        "Scenario",
        "U",
        "Model",
        "Split",
        "n_samples",
        "teacher_sr_mean",
        "gnn_sr_mean",
        "sr_ratio",
        "priority_corr",
        "power_mae_sched",
        "pred_sched_ratio",
        "true_sched_ratio",
        "schedule_match",
        "admission_precision",
        "admission_recall",
        "admission_jaccard",
        "test_data",
        "model_path",
    ]

    keep_cols = [c for c in keep_cols if c in df.columns]
    out = df[keep_cols].sort_values(["Scenario", "Model", "U"]).copy()
    out.to_csv(out_path, index=False)
    print(f">>> Saved summary CSV: {out_path}")


# ============================================================
# Plot helpers
# ============================================================

def plot_line_metric(
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    out_path: str,
    include_teacher: bool = False,
):
    if metric not in df.columns:
        print(f"[Skip] {metric} not found.")
        return

    d = df.dropna(subset=[metric]).copy()

    if len(d) == 0:
        print(f"[Skip] {metric} has no valid data.")
        return

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for curve, g in d.groupby("Curve"):
        g = g.sort_values("U")
        ax.plot(
            g["U"],
            g[metric],
            marker="o",
            linewidth=2,
            label=curve,
        )

    if include_teacher and "teacher_sr_mean" in d.columns:
        # Teacher SR 理論上和 model 無關，但 CSV 每個 model 都有一列。
        # 因此依 scenario 取平均畫 teacher dashed line。
        for scenario, g in d.groupby("Scenario"):
            tg = (
                g.groupby("U", as_index=False)["teacher_sr_mean"]
                .mean()
                .sort_values("U")
            )
            ax.plot(
                tg["U"],
                tg["teacher_sr_mean"],
                marker="x",
                linestyle="--",
                linewidth=2,
                label=f"{scenario}-Teacher",
            )

    ax.set_xlabel("Number of UEs")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f">>> Saved: {out_path}")


def plot_sr_ratio(df: pd.DataFrame, out_path: str):
    plot_line_metric(
        df=df,
        metric="sr_ratio",
        ylabel="SR Ratio = GNN SR / Teacher SR",
        title="Static vs Trajectory: SR Ratio vs Number of UEs",
        out_path=out_path,
        include_teacher=False,
    )


def plot_gnn_sumrate(df: pd.DataFrame, out_path: str):
    plot_line_metric(
        df=df,
        metric="gnn_sr_mean",
        ylabel="Average Sum-rate",
        title="Static vs Trajectory: GNN Sum-rate vs Number of UEs",
        out_path=out_path,
        include_teacher=True,
    )


def plot_teacher_sumrate(df: pd.DataFrame, out_path: str):
    if "teacher_sr_mean" not in df.columns:
        print("[Skip] teacher_sr_mean not found.")
        return

    d = df.dropna(subset=["teacher_sr_mean"]).copy()

    # Teacher 每個 model 會重複，這裡對同 U / scenario 取平均。
    d = (
        d.groupby(["Scenario", "U"], as_index=False)["teacher_sr_mean"]
        .mean()
        .sort_values(["Scenario", "U"])
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for scenario, g in d.groupby("Scenario"):
        g = g.sort_values("U")
        ax.plot(
            g["U"],
            g["teacher_sr_mean"],
            marker="o",
            linewidth=2,
            label=f"{scenario}-Teacher",
        )

    ax.set_xlabel("Number of UEs")
    ax.set_ylabel("Average Teacher Sum-rate")
    ax.set_title("Static vs Trajectory: Teacher Sum-rate vs Number of UEs")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f">>> Saved: {out_path}")


def plot_priority_corr(df: pd.DataFrame, out_path: str):
    plot_line_metric(
        df=df,
        metric="priority_corr",
        ylabel="Priority Correlation",
        title="Static vs Trajectory: Priority Correlation vs Number of UEs",
        out_path=out_path,
        include_teacher=False,
    )


def plot_power_mae(df: pd.DataFrame, out_path: str):
    if "power_mae_sched" not in df.columns:
        print("[Skip] power_mae_sched not found.")
        return

    d = df.dropna(subset=["power_mae_sched"]).copy()

    if len(d) == 0:
        print("[Skip] No valid power_mae_sched data.")
        return

    plot_line_metric(
        df=d,
        metric="power_mae_sched",
        ylabel="Power MAE on Scheduled UEs",
        title="Static vs Trajectory: Power MAE vs Number of UEs",
        out_path=out_path,
        include_teacher=False,
    )


def plot_scheduled_ratio(df: pd.DataFrame, out_path: str, kq: int):
    """
    同時畫：
      - pred_sched_ratio
      - true_sched_ratio
      - theoretical capacity ratio min(1, KQ/U)
    """
    required = ["pred_sched_ratio", "true_sched_ratio"]

    for c in required:
        if c not in df.columns:
            print(f"[Skip] {c} not found.")
            return

    d = df.copy()

    fig, ax = plt.subplots(figsize=(9, 5.5))

    # Pred scheduled ratio
    for curve, g in d.groupby("Curve"):
        g = g.sort_values("U")
        ax.plot(
            g["U"],
            g["pred_sched_ratio"],
            marker="o",
            linewidth=2,
            label=f"{curve}-Pred",
        )

    # True scheduled ratio：teacher schedule
    # 這個也會依 model 重複，所以用 Scenario + U 平均。
    tg = (
        d.groupby(["Scenario", "U"], as_index=False)["true_sched_ratio"]
        .mean()
        .sort_values(["Scenario", "U"])
    )

    for scenario, g in tg.groupby("Scenario"):
        g = g.sort_values("U")
        ax.plot(
            g["U"],
            g["true_sched_ratio"],
            marker="s",
            linestyle="--",
            linewidth=2,
            label=f"{scenario}-TeacherSched",
        )

    # Theoretical capacity ratio
    U_values = sorted(d["U"].unique())
    theoretical = [min(1.0, float(kq) / float(u)) for u in U_values]

    ax.plot(
        U_values,
        theoretical,
        marker="x",
        linestyle=":",
        linewidth=2,
        label=f"Theoretical min(1, KQ/U), KQ={kq}",
    )

    ax.set_xlabel("Number of UEs")
    ax.set_ylabel("Scheduled UE Ratio")
    ax.set_title("Static vs Trajectory: Scheduled Ratio vs Number of UEs")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f">>> Saved: {out_path}")


def plot_admission_jaccard(df: pd.DataFrame, out_path: str):
    if "admission_jaccard" not in df.columns:
        print("[Skip] admission_jaccard not found.")
        return

    d = df.dropna(subset=["admission_jaccard"]).copy()

    if len(d) == 0:
        print("[Skip] No valid admission_jaccard data.")
        return

    plot_line_metric(
        df=d,
        metric="admission_jaccard",
        ylabel="Admission Jaccard Similarity",
        title="Static vs Trajectory: Admission Set Similarity vs Number of UEs",
        out_path=out_path,
        include_teacher=False,
    )


def plot_sr_gain_percent(df: pd.DataFrame, out_path: str):
    if "sr_ratio" not in df.columns:
        print("[Skip] sr_ratio not found.")
        return

    d = df.dropna(subset=["sr_ratio"]).copy()
    d["sr_gain_percent"] = (d["sr_ratio"] - 1.0) * 100.0

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for curve, g in d.groupby("Curve"):
        g = g.sort_values("U")
        ax.plot(
            g["U"],
            g["sr_gain_percent"],
            marker="o",
            linewidth=2,
            label=curve,
        )

    ax.axhline(0.0, linestyle="--", linewidth=1)

    ax.set_xlabel("Number of UEs")
    ax.set_ylabel("SR Gain Compared with Teacher (%)")
    ax.set_title("Static vs Trajectory: SR Gain (%) vs Number of UEs")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f">>> Saved: {out_path}")


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--static_csv",
        type=str,
        default="./cf_data/overload/results/eval_static_ue_sweep.csv",
    )
    ap.add_argument(
        "--traj_csv",
        type=str,
        default="./cf_data/traj_sweep/results/eval_traj_sweep.csv",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default="./cf_data/results/sweep_compare",
    )

    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--Q", type=int, default=2)

    args = ap.parse_args()

    ensure_dir(args.out_dir)

    df = load_all(args.static_csv, args.traj_csv)
    df = df.sort_values(["Scenario", "Model", "U"]).reset_index(drop=True)

    summary_csv = os.path.join(args.out_dir, "sweep_compare_summary.csv")
    save_summary(df, summary_csv)

    kq = int(args.K) * int(args.Q)

    plot_gnn_sumrate(
        df,
        os.path.join(args.out_dir, "fig1_gnn_sumrate_vs_U.png"),
    )

    plot_teacher_sumrate(
        df,
        os.path.join(args.out_dir, "fig2_teacher_sumrate_vs_U.png"),
    )

    plot_sr_ratio(
        df,
        os.path.join(args.out_dir, "fig3_sr_ratio_vs_U.png"),
    )

    plot_sr_gain_percent(
        df,
        os.path.join(args.out_dir, "fig4_sr_gain_percent_vs_U.png"),
    )

    plot_priority_corr(
        df,
        os.path.join(args.out_dir, "fig5_priority_corr_vs_U.png"),
    )

    plot_power_mae(
        df,
        os.path.join(args.out_dir, "fig6_power_mae_vs_U.png"),
    )

    plot_scheduled_ratio(
        df,
        os.path.join(args.out_dir, "fig7_scheduled_ratio_vs_U.png"),
        kq=kq,
    )

    plot_admission_jaccard(
        df,
        os.path.join(args.out_dir, "fig8_admission_jaccard_vs_U.png"),
    )

    print("")
    print("============================================================")
    print("Sweep comparison figures saved to:")
    print(args.out_dir)
    print("Summary CSV:")
    print(summary_csv)
    print("============================================================")


if __name__ == "__main__":
    main()