from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable


def flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """將巢狀 JSON 攤平成單層鍵值。"""
    out: dict[str, Any] = {}
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(flatten_dict(value, full_key))
        else:
            out[full_key] = value
            # 同時保留最末層鍵名，方便相容不同 JSON 結構
            out.setdefault(str(key), value)
    return out


def extract_last_json_object(text: str) -> dict[str, Any]:
    """
    從混合終端機輸出中擷取最後一個可解析的 JSON/dict 物件。
    """
    candidates: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()

    for match in re.finditer(r"\{", text):
        start = match.start()
        fragment = text[start:].lstrip()
        try:
            obj, _ = decoder.raw_decode(fragment)
            if isinstance(obj, dict):
                candidates.append(obj)
        except json.JSONDecodeError:
            pass

    if candidates:
        return candidates[-1]

    # 後備：支援 Python dict 單引號格式
    left = text.rfind("{")
    right = text.rfind("}")
    if left >= 0 and right > left:
        try:
            obj = ast.literal_eval(text[left : right + 1])
            if isinstance(obj, dict):
                return obj
        except (SyntaxError, ValueError):
            pass

    raise ValueError("找不到可解析的 JSON 結果。請確認評估程式有輸出 JSON。")


def load_result(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到結果檔：{path}")

    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        raise ValueError(f"結果檔為空：{path}")

    try:
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise ValueError(f"JSON 最外層必須是物件：{path}")
        return obj
    except json.JSONDecodeError:
        return extract_last_json_object(text)


def as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def first_number(flat: dict[str, Any], aliases: Iterable[str]) -> float | None:
    """依序尋找第一個存在且可轉成浮點數的欄位。"""
    for alias in aliases:
        if alias in flat:
            value = as_float(flat[alias])
            if value is not None:
                return value
    return None


def metric_pair(
    flat: dict[str, Any],
    mean_aliases: Iterable[str],
    std_aliases: Iterable[str],
) -> tuple[float | None, float | None]:
    return first_number(flat, mean_aliases), first_number(flat, std_aliases)


def fmt_number(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def fmt_mean_std(
    mean: float | None,
    std: float | None,
    digits: int = 4,
) -> str:
    if mean is None:
        return "—"
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def normalize_ratio(value: float | None) -> float | None:
    """
    合法率有些程式輸出 0~1，有些輸出 0~100。
    此函式統一轉成 0~1。
    """
    if value is None:
        return None
    if value > 1.0 + 1e-9 and value <= 100.0:
        return value / 100.0
    return value


def fmt_percent(
    mean: float | None,
    std: float | None,
    digits: int = 2,
) -> str:
    mean = normalize_ratio(mean)
    std = normalize_ratio(std)
    if mean is None:
        return "—"
    if std is None:
        return f"{100.0 * mean:.{digits}f}%"
    return f"{100.0 * mean:.{digits}f}% ± {100.0 * std:.{digits}f}%"


def build_row(name: str, raw: dict[str, Any]) -> dict[str, Any]:
    flat = flatten_dict(raw)

    baseline_sr = metric_pair(
        flat,
        ["baseline_sr_mean", "teacher_sr_mean", "baseline_sum_rate_mean", "baseline_sr"],
        ["baseline_sr_std", "teacher_sr_std", "baseline_sum_rate_std"],
    )
    gnn_sr = metric_pair(
        flat,
        [
            "gnn_sr_mean",
            "pred_sr_mean",
            "model_sr_mean",
            "fl_gnn_sr_mean",
            "l2o_sr_mean",
            "pred_sum_rate_mean",
        ],
        [
            "gnn_sr_std",
            "pred_sr_std",
            "model_sr_std",
            "fl_gnn_sr_std",
            "l2o_sr_std",
            "pred_sum_rate_std",
        ],
    )
    sr_ratio = metric_pair(
        flat,
        ["sr_ratio_mean", "sum_rate_ratio_mean", "ratio_mean", "sr_ratio"],
        ["sr_ratio_std", "sum_rate_ratio_std", "ratio_std"],
    )

    # 若 JSON 沒直接輸出 SR Ratio，使用逐場景平均值推導。
    if sr_ratio[0] is None and baseline_sr[0] not in (None, 0.0) and gnn_sr[0] is not None:
        sr_ratio = (gnn_sr[0] / baseline_sr[0], None)

    priority_corr = metric_pair(
        flat,
        [
            "priority_corr_mean",
            "priority_correlation_mean",
            "pred_priority_corr_mean",
            "priority_corr",
        ],
        [
            "priority_corr_std",
            "priority_correlation_std",
            "pred_priority_corr_std",
        ],
    )
    power_mae = metric_pair(
        flat,
        [
            "power_mae_sched_mean",
            "power_mae_mean",
            "pred_power_mae_mean",
            "power_mae_sched",
        ],
        [
            "power_mae_sched_std",
            "power_mae_std",
            "pred_power_mae_std",
        ],
    )
    power_rmse = metric_pair(
        flat,
        [
            "power_rmse_sched_mean",
            "power_rmse_mean",
            "pred_power_rmse_mean",
            "power_rmse_sched",
        ],
        [
            "power_rmse_sched_std",
            "power_rmse_std",
            "pred_power_rmse_std",
        ],
    )
    schedule_match = metric_pair(
        flat,
        [
            "schedule_match_mean",
            "sched_match_mean",
            "schedule_accuracy_mean",
            "matching_rate_mean",
        ],
        [
            "schedule_match_std",
            "sched_match_std",
            "schedule_accuracy_std",
            "matching_rate_std",
        ],
    )

    ue_one_rb_ok = metric_pair(
        flat,
        [
            "pred_ue_one_rb_ok_mean",
            "ue_one_rb_ok_mean",
            "pred_ue_assignment_ok_mean",
        ],
        [
            "pred_ue_one_rb_ok_std",
            "ue_one_rb_ok_std",
            "pred_ue_assignment_ok_std",
        ],
    )
    rb_capacity_ok = metric_pair(
        flat,
        [
            "pred_rb_capacity_ok_mean",
            "rb_capacity_ok_mean",
            "pred_capacity_ok_mean",
        ],
        [
            "pred_rb_capacity_ok_std",
            "rb_capacity_ok_std",
            "pred_capacity_ok_std",
        ],
    )
    pred_sched_ratio = metric_pair(
        flat,
        ["pred_sched_ratio_mean", "gnn_sched_ratio_mean", "pred_sched_ratio"],
        ["pred_sched_ratio_std", "gnn_sched_ratio_std"],
    )
    baseline_sched_ratio = metric_pair(
        flat,
        ["baseline_sched_ratio_mean", "teacher_sched_ratio_mean", "baseline_sched_ratio"],
        ["baseline_sched_ratio_std", "teacher_sched_ratio_std"],
    )

    pred_time_ms = metric_pair(
        flat,
        [
            "pred_time_ms_mean",
            "gnn_time_ms_mean",
            "inference_time_ms_mean",
            "model_time_ms_mean",
            "pred_inference_ms_mean",
        ],
        [
            "pred_time_ms_std",
            "gnn_time_ms_std",
            "inference_time_ms_std",
            "model_time_ms_std",
            "pred_inference_ms_std",
        ],
    )
    baseline_time_ms = metric_pair(
        flat,
        [
            "baseline_time_ms_mean",
            "teacher_time_ms_mean",
            "baseline_inference_ms_mean",
        ],
        [
            "baseline_time_ms_std",
            "teacher_time_ms_std",
            "baseline_inference_ms_std",
        ],
    )

    num_samples = first_number(flat, ["num_samples", "n_samples", "samples"])
    total_eval_sec = first_number(flat, ["total_eval_sec", "eval_total_sec", "total_seconds"])

    # 若只記錄總評估時間，換算每筆時間。
    eval_ms_per_sample = None
    if total_eval_sec is not None and num_samples not in (None, 0.0):
        eval_ms_per_sample = 1000.0 * total_eval_sec / num_samples

    speedup = metric_pair(
        flat,
        ["speedup_mean", "speedup", "acceleration_mean"],
        ["speedup_std", "acceleration_std"],
    )
    if (
        speedup[0] is None
        and baseline_time_ms[0] not in (None, 0.0)
        and pred_time_ms[0] not in (None, 0.0)
    ):
        speedup = (baseline_time_ms[0] / pred_time_ms[0], None)

    return {
        "場景": name,
        "Baseline SR": fmt_mean_std(*baseline_sr, digits=3),
        "GNN SR": fmt_mean_std(*gnn_sr, digits=3),
        "SR Ratio": fmt_mean_std(*sr_ratio, digits=4),
        "Priority Correlation": fmt_mean_std(*priority_corr, digits=4),
        "Power MAE": fmt_mean_std(*power_mae, digits=6),
        "Power RMSE": fmt_mean_std(*power_rmse, digits=6),
        "Schedule Match": fmt_percent(*schedule_match),
        "UE 單一 RB 合法率": fmt_percent(*ue_one_rb_ok),
        "RB 容量合法率": fmt_percent(*rb_capacity_ok),
        "GNN 排程率": fmt_percent(*pred_sched_ratio),
        "Baseline 排程率": fmt_percent(*baseline_sched_ratio),
        "GNN 時間 (ms)": fmt_mean_std(*pred_time_ms, digits=3),
        "Baseline 時間 (ms)": fmt_mean_std(*baseline_time_ms, digits=3),
        "總評估時間 (s)": fmt_number(total_eval_sec, digits=3),
        "每筆評估時間 (ms)": fmt_number(eval_ms_per_sample, digits=3),
        "加速比": (
            "—" if speedup[0] is None else fmt_mean_std(*speedup, digits=2) + "×"
        ),
        "樣本數": "—" if num_samples is None else str(int(round(num_samples))),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "—") for column in columns})


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = [
        "| " + " | ".join(str(row.get(column, "—")) for column in columns) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(ch, ch) for ch in str(text))


def latex_table(
    rows: list[dict[str, Any]],
    columns: list[str],
    caption: str,
    label: str,
) -> str:
    alignment = "l" + "c" * (len(columns) - 1)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        r"\resizebox{\columnwidth}{!}{%",
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\hline",
        " & ".join(latex_escape(c) for c in columns) + r" \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            " & ".join(latex_escape(row.get(c, "—")) for c in columns) + r" \\"
        )
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="將 Static/Trajectory 評估 JSON 轉成 CSV、Markdown 與 LaTeX 表格。"
    )
    parser.add_argument("--static", type=str, default=None, help="Static 評估 JSON 或 log")
    parser.add_argument("--traj", type=str, default=None, help="Trajectory 評估 JSON 或 log")
    parser.add_argument("--static_name", type=str, default="Static")
    parser.add_argument("--traj_name", type=str, default="Trajectory")
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    inputs: list[tuple[str, str]] = []
    if args.static:
        inputs.append((args.static_name, args.static))
    if args.traj:
        inputs.append((args.traj_name, args.traj))
    if not inputs:
        parser.error("至少要提供 --static 或 --traj。")

    rows: list[dict[str, Any]] = []
    for scenario, path in inputs:
        raw = load_result(path)
        rows.append(build_row(scenario, raw))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    main_columns = ["場景", "Baseline SR", "GNN SR", "SR Ratio"]
    quality_columns = [
        "場景",
        "Priority Correlation",
        "Power MAE",
        "Power RMSE",
        "Schedule Match",
    ]
    feasibility_columns = [
        "場景",
        "UE 單一 RB 合法率",
        "RB 容量合法率",
        "GNN 排程率",
        "Baseline 排程率",
        "GNN 時間 (ms)",
        "Baseline 時間 (ms)",
        "每筆評估時間 (ms)",
        "加速比",
        "樣本數",
    ]
    all_columns = list(rows[0].keys())

    write_csv(out_dir / "main_performance.csv", rows, main_columns)
    write_csv(out_dir / "prediction_quality.csv", rows, quality_columns)
    write_csv(out_dir / "feasibility_runtime.csv", rows, feasibility_columns)
    write_csv(out_dir / "all_metrics.csv", rows, all_columns)

    md = "\n\n".join(
        [
            "# 主要效能比較",
            markdown_table(rows, main_columns),
            "# 模型預測品質",
            markdown_table(rows, quality_columns),
            "# 可行性與運算時間",
            markdown_table(rows, feasibility_columns),
        ]
    )
    (out_dir / "result_tables.md").write_text(md + "\n", encoding="utf-8")

    tex = "\n\n".join(
        [
            latex_table(
                rows,
                main_columns,
                "Static 與 Trajectory 場景之主要效能比較",
                "tab:main_performance",
            ),
            latex_table(
                rows,
                quality_columns,
                "GNN 預測品質比較",
                "tab:prediction_quality",
            ),
            latex_table(
                rows,
                feasibility_columns,
                "資源配置可行性與運算時間比較",
                "tab:feasibility_runtime",
            ),
        ]
    )
    (out_dir / "result_tables.tex").write_text(tex + "\n", encoding="utf-8")

    print(">>> 結果表格已產生：")
    for name in [
        "main_performance.csv",
        "prediction_quality.csv",
        "feasibility_runtime.csv",
        "all_metrics.csv",
        "result_tables.md",
        "result_tables.tex",
    ]:
        print(f"    {out_dir / name}")

    print("\n>>> 主要效能比較")
    print(markdown_table(rows, main_columns))


if __name__ == "__main__":
    main()