# scripts/eval/benchmark_runtime_gnn_vs_baseline.py
import argparse
import csv
import os
import time
import random

import numpy as np
import torch

from src.sim.sim_config import SimConfig
from src.models.priority_gnn import PriorityGNN
from src.models.priority_power_gnn import PriorityPowerGNN

from scripts.eval.evaluate_gnn_fl import (
    resolve_npz_files,
    load_labeled_samples,
    build_graph_from_sample,
    priority_greedy_schedule,
    build_base_power_tensor,
)

# 依照你的 baseline1.py 位置調整。
# 若你的檔案是 src/baselines/baseline1.py，這行可以直接用。
try:
    from src.baselines.baseline1 import run_baseline1_simple
except Exception:
    try:
        from src.baseline1 import run_baseline1_simple
    except Exception as e:
        raise ImportError(
            "Cannot import run_baseline1_simple. "
            "Please make sure baseline1.py is located at "
            "src/baselines/baseline1.py or src/baseline1.py."
        ) from e


def set_seed(seed: int = 1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_if_cuda(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def summarize_times(times_ms):
    arr = np.asarray(times_ms, dtype=np.float64)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return {
            "mean_ms": float("nan"),
            "median_ms": float("nan"),
            "p95_ms": float("nan"),
            "std_ms": float("nan"),
        }

    return {
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "std_ms": float(np.std(arr)),
    }


def build_cfg(args, A_dim, U_dim, M_dim):
    cfg = SimConfig(seed=args.seed)
    cfg.n_ap = int(A_dim)
    cfg.n_ue = int(U_dim)
    cfg.M = int(M_dim)
    cfg.K = int(args.K)
    cfg.Q = int(args.Q)
    cfg.TopL = int(args.TopL)
    cfg.Ca = int(args.Ca)
    cfg.pmax = float(args.pmax)
    cfg.lambda_I = float(args.lambda_I)
    cfg.lambda_pc = float(args.lambda_pc)
    cfg.wmmse_iters = int(args.wmmse_iters)
    return cfg


def load_model(args, device):
    if args.model_type == "priority":
        model = PriorityGNN(
            in_channels=5,
            hidden_channels=int(args.hidden),
        ).to(device)

    elif args.model_type == "priority_power":
        model = PriorityPowerGNN(
            in_channels=5,
            hidden_channels=int(args.hidden),
            pmax=float(args.pmax),
            residual_scale=float(args.residual_scale),
        ).to(device)

    else:
        raise ValueError("model_type must be priority or priority_power")

    state = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    return model


def benchmark(args):
    set_seed(args.seed)

    device = torch.device(
        "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    )

    print(f">>> device: {device}")

    files = resolve_npz_files(args.test_data)
    samples = load_labeled_samples(files, stats_from=args.stats_from)

    beta_all = samples["beta"]
    pilot_all = samples["pilot"]
    ue_pos_all = samples["ue_pos"]
    ap_pos_all = samples["ap_pos"]
    H_all = samples["H"]
    Hhat_all = samples["Hhat"]
    A_all = samples["A"]
    S_all = samples["S"]
    p_all = samples["p"]
    mu = samples["mu"]
    sigma = samples["sigma"]

    Ns, A_dim, U_dim = beta_all.shape
    M_dim = H_all.shape[-1]

    if args.max_samples > 0:
        Ns = min(Ns, int(args.max_samples))

    print(f">>> benchmark samples: {Ns}")

    cfg = build_cfg(args, A_dim=A_dim, U_dim=U_dim, M_dim=M_dim)
    model = load_model(args, device)

    baseline_times = []
    gnn_times = []

    detail_rows = []

    # ============================================================
    # Warmup GNN
    # ============================================================
    warmup_n = min(int(args.warmup), Ns)

    print(f">>> GNN warmup samples: {warmup_n}")

    with torch.no_grad():
        for i in range(warmup_n):
            graph = build_graph_from_sample(
                beta_i=beta_all[i],
                pilot_i=pilot_all[i],
                ue_pos_i=ue_pos_all[i],
                ap_pos_i=ap_pos_all[i],
                A_i=A_all[i].astype(np.int32),
                S_i=S_all[i].astype(np.int32),
                p_i=p_all[i].astype(np.float32),
                mu=mu,
                sigma=sigma,
                topL_edges=int(args.topL_edges),
                scheduled_bonus=float(args.scheduled_bonus),
            ).to(device)

            ue_mask = graph.train_mask

            if args.model_type == "priority":
                pred_priority = model(
                    graph.x,
                    graph.edge_index,
                    graph.edge_weight,
                ).squeeze(-1)

            else:
                base_power = build_base_power_tensor(
                    num_nodes=int(graph.x.shape[0]),
                    ue_mask=ue_mask,
                    pmax=float(args.pmax),
                    mode=args.base_power_mode,
                    const_ratio=float(args.base_power_value),
                    device=device,
                )

                pred_priority, pred_power = model(
                    graph.x,
                    graph.edge_index,
                    graph.edge_weight,
                    base_power=base_power,
                )

                pred_priority = (
                    pred_priority.squeeze(-1)
                    if pred_priority.ndim > 1
                    else pred_priority
                )

            pred_pri_np = pred_priority[ue_mask].detach().cpu().numpy()

            _ = priority_greedy_schedule(
                beta=beta_all[i],
                pilot_id=pilot_all[i],
                A_mat=A_all[i].astype(np.int32),
                priority=pred_pri_np,
                K=int(cfg.K),
                Q=int(cfg.Q),
                lambda_I=float(cfg.lambda_I),
                lambda_pc=float(cfg.lambda_pc),
            )

    sync_if_cuda(device)

    # ============================================================
    # Benchmark loop
    # ============================================================
    with torch.no_grad():
        for i in range(Ns):
            beta_i = beta_all[i]
            pilot_i = pilot_all[i]
            ue_pos_i = ue_pos_all[i]
            ap_pos_i = ap_pos_all[i]
            H_i = H_all[i]
            Hhat_i = Hhat_all[i]
            A_i = A_all[i].astype(np.int32)
            S_i = S_all[i].astype(np.int32)
            p_i = p_all[i].astype(np.float32)

            # --------------------------------------------------------
            # Baseline-1 runtime
            # Top-L clustering + RB matching + LMMSE + WMMSE
            # --------------------------------------------------------
            rng = np.random.default_rng(int(args.seed) + i)

            t0 = time.perf_counter()

            _ = run_baseline1_simple(
                beta=beta_i,
                pilot_id=pilot_i,
                H=H_i,
                Hhat=Hhat_i,
                cfg=cfg,
                rng=rng,
            )

            t1 = time.perf_counter()
            baseline_ms = (t1 - t0) * 1000.0
            baseline_times.append(baseline_ms)

            # --------------------------------------------------------
            # GNN runtime
            # Graph construction + model forward + greedy decoder
            # --------------------------------------------------------
            sync_if_cuda(device)
            t2 = time.perf_counter()

            graph = build_graph_from_sample(
                beta_i=beta_i,
                pilot_i=pilot_i,
                ue_pos_i=ue_pos_i,
                ap_pos_i=ap_pos_i,
                A_i=A_i,
                S_i=S_i,
                p_i=p_i,
                mu=mu,
                sigma=sigma,
                topL_edges=int(args.topL_edges),
                scheduled_bonus=float(args.scheduled_bonus),
            ).to(device)

            ue_mask = graph.train_mask

            if args.model_type == "priority":
                pred_priority = model(
                    graph.x,
                    graph.edge_index,
                    graph.edge_weight,
                ).squeeze(-1)

            else:
                base_power = build_base_power_tensor(
                    num_nodes=int(graph.x.shape[0]),
                    ue_mask=ue_mask,
                    pmax=float(args.pmax),
                    mode=args.base_power_mode,
                    const_ratio=float(args.base_power_value),
                    device=device,
                )

                pred_priority, pred_power = model(
                    graph.x,
                    graph.edge_index,
                    graph.edge_weight,
                    base_power=base_power,
                )

                pred_priority = (
                    pred_priority.squeeze(-1)
                    if pred_priority.ndim > 1
                    else pred_priority
                )

                # 這行是為了確保 power head 真的被計算完成。
                _ = pred_power[ue_mask].detach()

            pred_pri_np = pred_priority[ue_mask].detach().cpu().numpy()

            _ = priority_greedy_schedule(
                beta=beta_i,
                pilot_id=pilot_i,
                A_mat=A_i,
                priority=pred_pri_np,
                K=int(cfg.K),
                Q=int(cfg.Q),
                lambda_I=float(cfg.lambda_I),
                lambda_pc=float(cfg.lambda_pc),
            )

            sync_if_cuda(device)
            t3 = time.perf_counter()

            gnn_ms = (t3 - t2) * 1000.0
            gnn_times.append(gnn_ms)

            detail_rows.append({
                "sample_id": int(i),
                "baseline_ms": float(baseline_ms),
                "gnn_ms": float(gnn_ms),
                "speedup": float(baseline_ms / gnn_ms) if gnn_ms > 0 else float("nan"),
            })

            if (i + 1) % int(args.print_every) == 0:
                b = summarize_times(baseline_times)
                g = summarize_times(gnn_times)
                speedup = b["mean_ms"] / g["mean_ms"] if g["mean_ms"] > 0 else float("nan")

                print(
                    f"[{i + 1}/{Ns}] "
                    f"baseline_mean={b['mean_ms']:.4f} ms | "
                    f"gnn_mean={g['mean_ms']:.4f} ms | "
                    f"speedup={speedup:.2f}x"
                )

    b = summarize_times(baseline_times)
    g = summarize_times(gnn_times)

    speedup_mean = b["mean_ms"] / g["mean_ms"] if g["mean_ms"] > 0 else float("nan")
    speedup_median = b["median_ms"] / g["median_ms"] if g["median_ms"] > 0 else float("nan")
    speedup_p95 = b["p95_ms"] / g["p95_ms"] if g["p95_ms"] > 0 else float("nan")

    summary_rows = [
        {
            "scenario": args.scenario_name,
            "method": "Baseline",
            "n_samples": int(Ns),
            "mean_ms": b["mean_ms"],
            "median_ms": b["median_ms"],
            "p95_ms": b["p95_ms"],
            "std_ms": b["std_ms"],
            "speedup_vs_baseline_mean": 1.0,
            "device": "CPU/Numpy",
            "description": "Top-L clustering + RB matching + LMMSE + WMMSE",
        },
        {
            "scenario": args.scenario_name,
            "method": "FL-GNN",
            "n_samples": int(Ns),
            "mean_ms": g["mean_ms"],
            "median_ms": g["median_ms"],
            "p95_ms": g["p95_ms"],
            "std_ms": g["std_ms"],
            "speedup_vs_baseline_mean": speedup_mean,
            "device": str(device),
            "description": "Graph construction + GNN forward + greedy decoder",
        },
    ]

    print("\n========== Runtime Benchmark Summary ==========")
    for row in summary_rows:
        print(row)

    if args.out_csv:
        out_dir = os.path.dirname(args.out_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        file_exists = os.path.exists(args.out_csv)

        with open(args.out_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))

            if not file_exists:
                writer.writeheader()

            for row in summary_rows:
                writer.writerow(row)

        print(f"\n>>> Appended runtime summary to: {args.out_csv}")

    if args.out_detail_csv:
        out_dir = os.path.dirname(args.out_detail_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        with open(args.out_detail_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
            writer.writeheader()
            writer.writerows(detail_rows)

        print(f">>> Saved runtime detail to: {args.out_detail_csv}")

    return {
        "baseline": b,
        "gnn": g,
        "speedup_mean": speedup_mean,
        "speedup_median": speedup_median,
        "speedup_p95": speedup_p95,
    }


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--scenario_name", type=str, default="static")
    ap.add_argument("--model_type", type=str, default="priority_power", choices=["priority", "priority_power"])
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--test_data", type=str, required=True)
    ap.add_argument("--stats_from", type=str, required=True)

    ap.add_argument("--out_csv", type=str, default="./results/fft1024/runtime_benchmark.csv")
    ap.add_argument("--out_detail_csv", type=str, default=None)

    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--topL_edges", type=int, default=8)
    ap.add_argument("--scheduled_bonus", type=float, default=1.0)

    ap.add_argument("--pmax", type=float, default=0.1)
    ap.add_argument("--residual_scale", type=float, default=0.5)
    ap.add_argument("--base_power_mode", type=str, default="half", choices=["half", "full", "const"])
    ap.add_argument("--base_power_value", type=float, default=0.5)

    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--Q", type=int, default=2)
    ap.add_argument("--TopL", type=int, default=8)
    ap.add_argument("--Ca", type=int, default=16)
    ap.add_argument("--lambda_I", type=float, default=0.25)
    ap.add_argument("--lambda_pc", type=float, default=3.0)
    ap.add_argument("--wmmse_iters", type=int, default=15)

    ap.add_argument("--max_samples", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--print_every", type=int, default=25)

    ap.add_argument("--seed", type=int, default=9999)
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])

    args = ap.parse_args()
    benchmark(args)


if __name__ == "__main__":
    main()