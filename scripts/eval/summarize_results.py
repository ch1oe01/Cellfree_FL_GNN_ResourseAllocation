import argparse
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="./cf_data/results/eval_results.csv")
    ap.add_argument("--out", type=str, default="./cf_data/results/eval_summary_sorted.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    keep_cols = [
        "dataset",
        "model_name",
        "model_type",
        "split_mode",
        "n_samples",
        "priority_loss",
        "priority_corr",
        "power_mae_sched",
        "power_rmse_sched",
        "teacher_sr_mean",
        "gnn_sr_mean",
        "sr_ratio",
        "pred_sched_ratio",
        "true_sched_ratio",
        "schedule_match",
        "sr_power_mode",
    ]

    keep_cols = [c for c in keep_cols if c in df.columns]
    out = df[keep_cols].copy()

    if "sr_ratio" in out.columns:
        out = out.sort_values(by="sr_ratio", ascending=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)

    print("\n========== Summary Sorted by SR Ratio ==========")
    print(out)

    out.to_csv(args.out, index=False)
    print(f"\nSaved summary to: {args.out}")


if __name__ == "__main__":
    main()