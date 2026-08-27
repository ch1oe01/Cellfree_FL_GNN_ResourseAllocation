import json
from pathlib import Path

import pandas as pd


RESULT_DIR = Path("./results_ap16/eval")


def infer_scene_and_split(filename: str):
    name = filename.lower()

    if "static" in name:
        scene = "Static AP16"
    elif "traj" in name or "trajectory" in name:
        scene = "Trajectory AP16"
    else:
        scene = "AP16"

    if "noniid_priority" in name or "non_iid_priority" in name:
        split = "Non-IID Priority"
    elif "noniid_beta" in name or "non_iid_beta" in name:
        split = "Non-IID Beta"
    elif "parts" in name:
        split = "Parts"
    elif "iid" in name:
        split = "IID"
    else:
        split = "-"

    return scene, split


def find_column(df: pd.DataFrame, candidates):
    """
    自動尋找欄位名稱。
    只要欄位名稱包含候選字串，就視為符合。
    """
    lower_cols = {c.lower(): c for c in df.columns}

    for cand in candidates:
        cand = cand.lower()
        for lower_name, original_name in lower_cols.items():
            if cand in lower_name:
                return original_name

    return None


def mean_std_text(series, digits=3):
    series = pd.to_numeric(series, errors="coerce").dropna()

    if len(series) == 0:
        return "-", None, None

    mean = series.mean()
    std = series.std(ddof=1) if len(series) > 1 else 0.0

    return f"{mean:.{digits}f} ± {std:.{digits}f}", mean, std


def read_eval_csv(path: Path):
    df = pd.read_csv(path)

    baseline_col = find_column(
        df,
        [
            "baseline_sr",
            "baseline_sum_rate",
            "baseline sum",
            "teacher_sr",
            "teacher_sum_rate",
            "baseline_rate",
            "baseline",
        ],
    )

    flgnn_col = find_column(
        df,
        [
            "fl_gnn_sr",
            "fl-gnn_sr",
            "gnn_sr",
            "model_sr",
            "pred_sr",
            "flgnn",
            "gnn",
        ],
    )

    ratio_col = find_column(
        df,
        [
            "sr_ratio",
            "ratio",
            "fl_gnn_over_baseline",
            "gnn_over_baseline",
        ],
    )

    if baseline_col is None:
        raise ValueError(f"{path.name} 找不到 Baseline SR 欄位，實際欄位：{df.columns.tolist()}")

    if flgnn_col is None:
        raise ValueError(f"{path.name} 找不到 FL-GNN SR 欄位，實際欄位：{df.columns.tolist()}")

    baseline_text, baseline_mean, baseline_std = mean_std_text(df[baseline_col], digits=3)
    flgnn_text, flgnn_mean, flgnn_std = mean_std_text(df[flgnn_col], digits=3)

    if ratio_col is not None:
        ratio_text, ratio_mean, ratio_std = mean_std_text(df[ratio_col], digits=4)
    else:
        baseline = pd.to_numeric(df[baseline_col], errors="coerce")
        flgnn = pd.to_numeric(df[flgnn_col], errors="coerce")
        ratio = flgnn / baseline
        ratio_text, ratio_mean, ratio_std = mean_std_text(ratio, digits=4)

    scene, split = infer_scene_and_split(path.name)

    return {
        "場景": scene,
        "資料切分方式": split,
        "Baseline SR": baseline_text,
        "FL-GNN SR": flgnn_text,
        "SR Ratio": ratio_text,
        "Baseline SR mean": baseline_mean,
        "Baseline SR std": baseline_std,
        "FL-GNN SR mean": flgnn_mean,
        "FL-GNN SR std": flgnn_std,
        "SR Ratio mean": ratio_mean,
        "SR Ratio std": ratio_std,
        "來源檔案": path.name,
    }


def sort_rows(df: pd.DataFrame):
    scene_order = {
        "Static AP16": 0,
        "Trajectory AP16": 1,
    }

    split_order = {
        "IID": 0,
        "Non-IID Beta": 1,
        "Non-IID Priority": 2,
        "Parts": 3,
    }

    df["_scene_order"] = df["場景"].map(scene_order).fillna(99)
    df["_split_order"] = df["資料切分方式"].map(split_order).fillna(99)

    df = df.sort_values(["_scene_order", "_split_order", "來源檔案"])
    df = df.drop(columns=["_scene_order", "_split_order"])

    return df


def main():
    if not RESULT_DIR.exists():
        raise FileNotFoundError(f"找不到資料夾：{RESULT_DIR}")

    csv_files = sorted(RESULT_DIR.glob("*.csv"))

    # 避免把自己輸出的彙整表再讀進去
    csv_files = [
        p for p in csv_files
        if "show_result_table" not in p.name
        and "result_table" not in p.name
    ]

    if not csv_files:
        print(f"找不到 eval csv：{RESULT_DIR}/*.csv")
        print("請先跑 eval_gnn_final.py 產生 *_eval.csv")
        return

    rows = []

    for p in csv_files:
        try:
            rows.append(read_eval_csv(p))
        except Exception as e:
            print(f"[WARN] 跳過 {p.name}，原因：{e}")

    if not rows:
        print("沒有成功讀到任何結果。請檢查 CSV 欄位名稱。")
        return

    df = pd.DataFrame(rows)
    df = sort_rows(df)

    display_cols = [
        "場景",
        "資料切分方式",
        "Baseline SR",
        "FL-GNN SR",
        "SR Ratio",
    ]

    display_df = df[display_cols]

    print("\nAP16 泛化結果表（mean ± std）")
    print(display_df.to_markdown(index=False))

    # 儲存展示用表格
    out_csv = RESULT_DIR / "ap16_show_result_table_mean_std.csv"
    display_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # 儲存含數值欄位的完整表格，方便之後畫圖或再整理
    out_full_csv = RESULT_DIR / "ap16_show_result_table_mean_std_full.csv"
    df.to_csv(out_full_csv, index=False, encoding="utf-8-sig")

    print(f"\n已輸出展示表格：{out_csv}")
    print(f"已輸出完整數值表格：{out_full_csv}")


if __name__ == "__main__":
    main()
    