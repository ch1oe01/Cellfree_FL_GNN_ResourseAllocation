import json
import re
from pathlib import Path

import pandas as pd


RESULT_DIR = Path("./results_ap16/eval")


def find_value_from_dict(d, candidates):
    """
    從 summary.json 裡面找可能的欄位名稱。
    """
    lower_map = {str(k).lower(): v for k, v in d.items()}

    for cand in candidates:
        cand = cand.lower()
        for k, v in lower_map.items():
            if cand in k:
                return v

    return None


def find_column(df, candidates):
    """
    從 csv 裡面找可能的欄位名稱。
    """
    cols = list(df.columns)
    lower_cols = {c.lower(): c for c in cols}

    for cand in candidates:
        cand = cand.lower()
        for lc, original in lower_cols.items():
            if cand in lc:
                return original

    return None


def infer_scene_and_split(filename):
    """
    根據檔名推估場景與資料切分方式。
    """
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


def read_from_json(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)

    baseline = find_value_from_dict(
        d,
        [
            "baseline_sr",
            "baseline sum",
            "teacher_sr",
            "baseline_rate",
            "baseline",
        ],
    )

    flgnn = find_value_from_dict(
        d,
        [
            "gnn_sr",
            "fl_gnn_sr",
            "fl-gnn_sr",
            "model_sr",
            "pred_sr",
            "flgnn",
            "gnn",
        ],
    )

    ratio = find_value_from_dict(
        d,
        [
            "sr_ratio",
            "ratio",
            "fl_gnn_over_baseline",
            "gnn_over_baseline",
        ],
    )

    scene, split = infer_scene_and_split(path.name)

    return {
        "來源檔案": path.name,
        "場景": scene,
        "資料切分方式": split,
        "Baseline SR": baseline,
        "FL-GNN SR": flgnn,
        "SR Ratio": ratio,
    }


def read_from_csv(path):
    df = pd.read_csv(path)

    baseline_col = find_column(
        df,
        [
            "baseline_sr",
            "baseline sum",
            "teacher_sr",
            "baseline_rate",
            "baseline",
        ],
    )

    flgnn_col = find_column(
        df,
        [
            "gnn_sr",
            "fl_gnn_sr",
            "fl-gnn_sr",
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

    baseline = df[baseline_col].mean() if baseline_col else None
    flgnn = df[flgnn_col].mean() if flgnn_col else None

    if ratio_col:
        ratio = df[ratio_col].mean()
    elif baseline is not None and flgnn is not None and baseline != 0:
        ratio = flgnn / baseline
    else:
        ratio = None

    scene, split = infer_scene_and_split(path.name)

    return {
        "來源檔案": path.name,
        "場景": scene,
        "資料切分方式": split,
        "Baseline SR": baseline,
        "FL-GNN SR": flgnn,
        "SR Ratio": ratio,
    }


def fmt(x, digits=4):
    if x is None:
        return "-"
    try:
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)


def main():
    if not RESULT_DIR.exists():
        raise FileNotFoundError(f"找不到資料夾：{RESULT_DIR}")

    rows = []

    json_files = sorted(RESULT_DIR.glob("*summary.json"))
    csv_files = sorted(RESULT_DIR.glob("*.csv"))

    for p in json_files:
        try:
            rows.append(read_from_json(p))
        except Exception as e:
            print(f"[WARN] 無法讀取 JSON：{p}，原因：{e}")

    if not rows:
        for p in csv_files:
            try:
                rows.append(read_from_csv(p))
            except Exception as e:
                print(f"[WARN] 無法讀取 CSV：{p}，原因：{e}")

    if not rows:
        print("沒有找到可用的評估結果。請先確認 ./results_ap16/eval 裡面有 csv 或 summary.json。")
        return

    out = pd.DataFrame(rows)

    # 只保留展示需要的欄位
    out = out[
        [
            "場景",
            "資料切分方式",
            "Baseline SR",
            "FL-GNN SR",
            "SR Ratio",
            "來源檔案",
        ]
    ]

    # 格式化
    display = out.copy()
    display["Baseline SR"] = display["Baseline SR"].apply(lambda x: fmt(x, 4))
    display["FL-GNN SR"] = display["FL-GNN SR"].apply(lambda x: fmt(x, 4))
    display["SR Ratio"] = display["SR Ratio"].apply(lambda x: fmt(x, 4))

    print("\nAP16 泛化結果表")
    print(display.to_markdown(index=False))

    save_path = RESULT_DIR / "ap16_show_result_table.csv"
    out.to_csv(save_path, index=False, encoding="utf-8-sig")

    print(f"\n已輸出：{save_path}")


if __name__ == "__main__":
    main()