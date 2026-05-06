import argparse
import os
import time
import csv

import numpy as np
import torch

from src.sim.sim_config import SimConfig
from src.baselines.baseline1 import run_baseline1_simple
from src.models.priority_gnn import PriorityGNN
from src.models.priority_power_gnn import PriorityPowerGNN

from scripts.eval.evaluate_gnn_fl import (
    resolve_npz_files,
    load_labeled_samples,
    build_graph_from_sample,
    priority_greedy_schedule,
    build_base_power_tensor,
)


def sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def mean_std(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.mean(x)), float(np.std(x))


def benchmark(args):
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

    Ns = min(Ns, int(args.max_samples))
    print(f">>> benchmarking samples: {Ns}")

    priority_model = None
    priority_power_model = None

    if args.priority_model:
        priority_model = PriorityGNN(
            in_channels=5,
            hidden_channels=int(args.hidden),
        ).to(device)
        priority_model.load_state_dict(torch.load(args.priority_model, map_location=device))
        priority_model.eval()

    if args.priority_power_model:
        priority_power_model = PriorityPowerGNN(
            in_channels=5,
            hidden_channels=int(args.hidden),
            pmax=float(args.pmax),
            residual_scale=float(args.residual_scale),
        ).to(device)
        priority_power_model.load_state_dict(torch.load(args.priority_power_model, map_location=device))
        priority_power_model.eval()

    baseline_times = []
    priority_times = []
    priority_power_times = []

    rng = np.random.default_rng(args.seed)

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

        if args.run_baseline:
            t0 = time.perf_counter()

            _ = run_baseline1_simple(
                beta_i,
                pilot_i,
                H_i,
                Hhat_i,
                cfg,
                rng=rng,
            )

            t1 = time.perf_counter()
            baseline_times.append((t1 - t0) * 1000.0)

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

        if priority_model is not None:
            sync_if_cuda(device)
            t0 = time.perf_counter()

            with torch.no_grad():
                pred_priority = priority_model(
                    graph.x,
                    graph.edge_index,
                    graph.edge_weight,
                ).squeeze(-1)

                pred_pri_np = pred_priority[graph.train_mask].detach().cpu().numpy()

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
            t1 = time.perf_counter()
            priority_times.append((t1 - t0) * 1000.0)

        if priority_power_model is not None:
            base_power = build_base_power_tensor(
                num_nodes=int(graph.x.shape[0]),
                ue_mask=graph.train_mask,
                pmax=float(args.pmax),
                mode=args.base_power_mode,
                const_ratio=float(args.base_power_value),
                device=device,
            )

            sync_if_cuda(device)
            t0 = time.perf_counter()

            with torch.no_grad():
                pred_priority, pred_power = priority_power_model(
                    graph.x,
                    graph.edge_index,
                    graph.edge_weight,
                    base_power=base_power,
                )

                pred_pri_np = pred_priority[graph.train_mask].detach().cpu().numpy()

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
            t1 = time.perf_counter()
            priority_power_times.append((t1 - t0) * 1000.0)

    rows = []

    if baseline_times:
        m, s = mean_std(baseline_times)
        rows.append({"method": "Baseline-1 Teacher", "avg_ms": m, "std_ms": s, "n_samples": Ns})

    if priority_times:
        m, s = mean_std(priority_times)
        rows.append({"method": "PriorityGNN Inference", "avg_ms": m, "std_ms": s, "n_samples": Ns})

    if priority_power_times:
        m, s = mean_std(priority_power_times)
        rows.append({"method": "PriorityPowerGNN Inference", "avg_ms": m, "std_ms": s, "n_samples": Ns})

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "avg_ms", "std_ms", "n_samples"])
        writer.writeheader()
        writer.writerows(rows)

    print("\n========== Runtime Results ==========")
    for r in rows:
        print(r)

    print(f"\nSaved to: {args.out_csv}")


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--test_data", type=str, required=True)
    ap.add_argument("--stats_from", type=str, required=True)

    ap.add_argument("--priority_model", type=str, default="")
    ap.add_argument("--priority_power_model", type=str, default="")

    ap.add_argument("--run_baseline", action="store_true")

    ap.add_argument("--out_csv", type=str, default="./cf_data/results/runtime/runtime_results.csv")

    ap.add_argument("--max_samples", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=64)

    ap.add_argument("--topL_edges", type=int, default=8)
    ap.add_argument("--scheduled_bonus", type=float, default=1.0)

    ap.add_argument("--pmax", type=float, default=0.1)
    ap.add_argument("--residual_scale", type=float, default=0.35)
    ap.add_argument("--base_power_mode", type=str, default="half", choices=["half", "full", "const"])
    ap.add_argument("--base_power_value", type=float, default=0.5)

    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--Q", type=int, default=2)
    ap.add_argument("--TopL", type=int, default=8)
    ap.add_argument("--Ca", type=int, default=16)
    ap.add_argument("--lambda_I", type=float, default=0.25)
    ap.add_argument("--lambda_pc", type=float, default=3.0)
    ap.add_argument("--wmmse_iters", type=int, default=15)

    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])

    args = ap.parse_args()
    benchmark(args)


if __name__ == "__main__":
    main()