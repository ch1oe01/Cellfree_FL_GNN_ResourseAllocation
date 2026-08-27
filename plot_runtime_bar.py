import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def load_json(path: str) -> dict[str, Any]:
    """讀取 Runtime Benchmark 產生的 JSON 摘要檔。"""
    json_path = Path(path)

    if not json_path.exists():
        raise FileNotFoundError(f"找不到 JSON 檔案：{json_path}")

    with json_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_mean_value(
    data: dict[str, Any],
    method: str,
) -> float:
    """
    同時支援舊版與新版 Runtime JSON 欄位。

    Baseline 可接受：
      baseline_time_ms_mean
      baseline_time_ms.mean
      baseline.mean

    GNN 可接受：
      pred_time_ms_mean
      gnn_time_ms_mean
      gnn_time_ms.mean
      gnn.mean
    """
    method = method.lower()

    if method == "baseline":
        flat_candidates = [
            "baseline_time_ms_mean",
            "baseline_mean_ms",
        ]
        nested_candidates = [
            ("baseline_time_ms", "mean"),
            ("baseline", "mean"),
        ]
    elif method == "gnn":
        flat_candidates = [
            "gnn_time_ms_mean",
            "pred_time_ms_mean",
            "gnn_mean_ms",
        ]
        nested_candidates = [
            ("gnn_time_ms", "mean"),
            ("pred_time_ms", "mean"),
            ("gnn", "mean"),
        ]
    else:
        raise ValueError(f"未知 method：{method}")

    for key in flat_candidates:
        if key in data:
            return float(data[key])

    for parent, child in nested_candidates:
        value = data.get(parent)
        if isinstance(value, dict) and child in value:
            return float(value[child])

    available = ", ".join(sorted(data.keys()))
    raise KeyError(
        f"JSON 中找不到 {method} 的平均 Runtime 欄位。\n"
        f"目前可用欄位：{available}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="繪製 Static 與 Trajectory 的純 CPU Runtime 比較圖。"
    )

    parser.add_argument(
        "--static_json",
        default=(
            "./results_main_runtime_cpu/"
            "static_main_cpu_fair_2000_runtime_summary.json"
        ),
    )
    parser.add_argument(
        "--trajectory_json",
        default=(
            "./results_main_runtime_cpu/"
            "traj_main_cpu_fair_2000_runtime_summary.json"
        ),
    )
    parser.add_argument(
        "--output_png",
        default=(
            "./results_main_runtime_cpu/figures/"
            "runtime_bar_comparison_cpu_fair.png"
        ),
    )
    parser.add_argument(
        "--output_pdf",
        default=(
            "./results_main_runtime_cpu/figures/"
            "runtime_bar_comparison_cpu_fair.pdf"
        ),
    )

    args = parser.parse_args()

    output_png = Path(args.output_png)
    output_pdf = Path(args.output_pdf)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    # =========================================================
    # 1. 讀取 Static 與 Trajectory 結果
    # =========================================================
    static_data = load_json(args.static_json)
    trajectory_data = load_json(args.trajectory_json)

    scenarios = ["Static", "Trajectory"]

    baseline_means = [
        get_mean_value(static_data, "baseline"),
        get_mean_value(trajectory_data, "baseline"),
    ]

    gnn_means = [
        get_mean_value(static_data, "gnn"),
        get_mean_value(trajectory_data, "gnn"),
    ]

    speedups = [
        baseline / gnn
        for baseline, gnn in zip(baseline_means, gnn_means)
    ]

    # =========================================================
    # 2. 字體大小設定
    # =========================================================
    axis_label_fontsize = 27
    tick_fontsize = 21
    value_fontsize = 18
    speedup_fontsize = 18
    legend_fontsize = 20

    # =========================================================
    # 3. 柱狀位置設定
    # =========================================================
    x = np.array([0.0, 0.72])
    bar_width = 0.22

    # =========================================================
    # 4. 建立圖表
    # =========================================================
    fig, ax = plt.subplots(figsize=(9.5, 6.8))

    baseline_bars = ax.bar(
        x - bar_width / 2,
        baseline_means,
        bar_width,
        label="Baseline (CPU)",
    )

    gnn_bars = ax.bar(
        x + bar_width / 2,
        gnn_means,
        bar_width,
        label="GNN (CPU)",
    )

    maximum_value = max(baseline_means + gnn_means)
    value_offset = maximum_value * 0.012

    # =========================================================
    # 5. 柱頂數值
    # =========================================================
    for bar in baseline_bars:
        height = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + value_offset,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=value_fontsize,
        )

    for bar in gnn_bars:
        height = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + value_offset,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=value_fontsize,
        )

    # 在每一組柱狀圖上方標示純 CPU 加速比。
    for index, speedup in enumerate(speedups):
        group_top = max(
            baseline_means[index],
            gnn_means[index],
        )
        ax.text(
            x[index],
            group_top + maximum_value * 0.080,
            f"{speedup:.2f}×",
            ha="center",
            va="bottom",
            fontsize=speedup_fontsize,
            fontweight="bold",
        )

    # =========================================================
    # 6. 座標軸、圖例與格線
    # =========================================================
    ax.set_xlabel(
        "Scenario",
        fontsize=axis_label_fontsize,
        labelpad=12,
    )

    ax.set_ylabel(
        "Average Runtime (ms)",
        fontsize=axis_label_fontsize,
        labelpad=12,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        scenarios,
        fontsize=tick_fontsize,
    )

    ax.tick_params(
        axis="x",
        labelsize=tick_fontsize,
    )
    ax.tick_params(
        axis="y",
        labelsize=tick_fontsize,
    )

    ax.legend(
        fontsize=legend_fontsize,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
        borderaxespad=0.0,
    )

    ax.grid(
        axis="y",
        alpha=0.3,
    )
    ax.set_axisbelow(True)

    ax.set_xlim(
        x[0] - 0.35,
        x[-1] + 0.35,
    )
    ax.set_ylim(
        0,
        maximum_value * 1.20,
    )

    # =========================================================
    # 7. 儲存圖檔
    # =========================================================
    plt.tight_layout(rect=[0, 0, 1, 0.91])

    fig.savefig(
        output_png,
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        output_pdf,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(">>> 純 CPU Runtime 比較圖已完成")
    print(f">>> PNG：{output_png}")
    print(f">>> PDF：{output_pdf}")
    print()

    for scenario, baseline, gnn, speedup in zip(
        scenarios,
        baseline_means,
        gnn_means,
        speedups,
    ):
        print(
            f"{scenario:10s} | "
            f"Baseline={baseline:.3f} ms | "
            f"GNN={gnn:.3f} ms | "
            f"Speedup={speedup:.2f}x"
        )


if __name__ == "__main__":
    main()