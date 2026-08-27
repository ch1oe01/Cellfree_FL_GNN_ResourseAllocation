import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from torch_geometric.data import Data

from src.sim.sim_config import SimConfig
from src.baselines.baseline1 import run_baseline1_simple, init_topL_clustering
from src.phy.common import local_lmmse_combining, effective_coupling, wmmse_power
from src.models.priority_gnn import PriorityGNN
from src.models.priority_power_gnn import PriorityPowerGNN


def flatten_samplewise(arr, tail):
    if arr.ndim == tail:
        return arr.reshape((1,) + arr.shape)
    lead = int(np.prod(arr.shape[:-tail]))
    return arr.reshape((lead,) + arr.shape[-tail:])


def flatten_channel(arr, A, U):
    if arr.shape[-3] == A and arr.shape[-2] == U:
        return flatten_samplewise(arr, 3).astype(np.complex64)
    if arr.ndim >= 5 and arr.shape[-4] == A and arr.shape[-3] == U:
        flat = flatten_samplewise(arr, 4)
        fc = flat.shape[-1] // 2
        return flat[..., fc].astype(np.complex64)
    raise ValueError(f"Unsupported channel shape: {arr.shape}")


def flatten_positions(beta, ue_pos, ap_pos):
    if beta.ndim == 3:
        return flatten_samplewise(ue_pos, 2), flatten_samplewise(ap_pos, 2)

    N, T, A, U = beta.shape

    if ue_pos.ndim == 4:
        ue_f = ue_pos.reshape(N * T, U, 3)
    else:
        ue_f = np.repeat(ue_pos[:, None, :, :], T, axis=1).reshape(N * T, U, 3)

    if ap_pos.ndim == 4:
        ap_f = ap_pos.reshape(N * T, A, 3)
    else:
        ap_f = np.repeat(ap_pos[:, None, :, :], T, axis=1).reshape(N * T, A, 3)

    return ue_f, ap_f


def load_stats(path):
    d = np.load(path)
    if "beta_mu_db" in d.files and "beta_sigma_db" in d.files:
        mu = float(d["beta_mu_db"])
        sigma = float(d["beta_sigma_db"])
    else:
        beta = d["beta"].astype(np.float32)
        beta_db = 10.0 * np.log10(beta + 1e-12)
        mu = float(np.mean(beta_db))
        sigma = float(np.std(beta_db))
    return mu, max(sigma, 1e-6)


def resolve_files(npz=None, prefix=None):
    files = []
    if npz:
        files.append(npz)
    if prefix:
        files.extend(sorted(glob.glob(prefix + ".part*.npz")))
    if not files:
        raise FileNotFoundError("No files found.")
    return files


def load_flat(files):
    packs = []
    for f in files:
        d = np.load(f)
        beta = d["beta"]
        A = beta.shape[-2]
        U = beta.shape[-1]

        beta_f = flatten_samplewise(beta, 2).astype(np.float32)
        pilot_f = flatten_samplewise(d["pilot"], 1).astype(np.int64)
        H_f = flatten_channel(d["H"], A, U)
        Hhat_f = flatten_channel(d["Hhat"], A, U)
        ue_f, ap_f = flatten_positions(beta, d["ue_pos"], d["ap_pos"])

        packs.append({
            "file": f,
            "beta": beta_f,
            "pilot": pilot_f,
            "H": H_f,
            "Hhat": Hhat_f,
            "ue_pos": ue_f,
            "ap_pos": ap_f,
            "Ns": beta_f.shape[0],
        })
    return packs


def build_graph(beta, pilot, ue_pos, ap_pos, mu, sigma, topL_edges):
    A, U = beta.shape
    num_nodes = A + U

    tau_p = int(np.max(pilot) + 1) if pilot.size > 0 else 1
    tau_p = max(tau_p, 1)

    x = np.zeros((num_nodes, 5), dtype=np.float32)
    x[:A, 0] = 0.0
    x[:A, 1:4] = ap_pos / 1000.0
    x[:A, 4] = 0.0

    x[A:, 0] = 1.0
    x[A:, 1:4] = ue_pos / 1000.0
    x[A:, 4] = pilot.astype(np.float32) / max(tau_p - 1, 1)

    beta_db = 10.0 * np.log10(beta + 1e-12)
    z = (beta_db - mu) / sigma
    beta_w = 1.0 / (1.0 + np.exp(-z))
    beta_w = np.clip(beta_w, 1e-4, 1.0).astype(np.float32)

    topL_edges = max(1, min(int(topL_edges), A))

    edge_indices = []
    edge_weights = []

    for u in range(U):
        ap_idx = np.argsort(-beta[:, u])[:topL_edges]
        ue_idx = A + u
        for a in ap_idx:
            w = float(beta_w[a, u])
            edge_indices.append([a, ue_idx])
            edge_indices.append([ue_idx, a])
            edge_weights.extend([w, w])

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[A:] = True

    return Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=torch.tensor(edge_indices, dtype=torch.long).t().contiguous(),
        edge_weight=torch.tensor(edge_weights, dtype=torch.float32),
        train_mask=train_mask,
    )


def build_proxy_kappa(beta, A_mat):
    return (A_mat @ beta).astype(np.float32)


def priority_greedy_schedule(beta, pilot, A_mat, priority, cfg):
    U = A_mat.shape[0]
    K = int(cfg.K)
    Q = int(cfg.Q)
    kappa = build_proxy_kappa(beta, A_mat)

    groups = [[] for _ in range(K)]
    load = np.zeros(K, dtype=np.int32)

    order = np.argsort(-priority)
    sched_users = order[: min(U, K * Q)]

    def incr_cost(u, k):
        c = 0.0
        for v in groups[k]:
            base = float(kappa[u, v] + kappa[v, u])
            pc = float(cfg.lambda_pc * base) if pilot[u] == pilot[v] else 0.0
            c += float(cfg.lambda_I * base + pc)
        return c

    for u in sched_users:
        best_k = None
        best_val = None

        for k in range(K):
            if load[k] >= Q:
                continue
            val = incr_cost(int(u), k)
            if best_val is None or val < best_val:
                best_val = val
                best_k = k

        if best_k is not None:
            groups[best_k].append(int(u))
            load[best_k] += 1

    S = np.zeros((U, K), dtype=np.int32)
    for k in range(K):
        for u in groups[k]:
            S[u, k] = 1
    return S


def build_base_power(num_nodes, ue_mask, pmax, device):
    base = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    base[ue_mask] = 0.5 * float(pmax)
    return base


def load_model(args, device):
    if args.model_type == "priority_power":
        model = PriorityPowerGNN(
            in_channels=5,
            hidden_channels=args.hidden,
            pmax=args.pmax,
            residual_scale=args.residual_scale,
        ).to(device)
    else:
        model = PriorityGNN(
            in_channels=5,
            hidden_channels=args.hidden,
        ).to(device)

    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def gnn_allocate(model, graph, beta, pilot, H, Hhat, cfg, args, device):
    graph = graph.to(device)

    if args.model_type == "priority_power":
        base_power = build_base_power(
            graph.x.shape[0],
            graph.train_mask,
            cfg.pmax,
            device,
        )

        pred_priority, pred_power = model(
            graph.x,
            graph.edge_index,
            graph.edge_weight,
            base_power=base_power,
        )

        pred_priority = pred_priority[graph.train_mask].detach().cpu().numpy()
        pred_power = pred_power[graph.train_mask].detach().cpu().numpy()
        pred_power = np.clip(pred_power, 0.0, float(cfg.pmax)).astype(np.float32)

        A_mat = init_topL_clustering(beta, cfg)
        S = priority_greedy_schedule(beta, pilot, A_mat, pred_priority, cfg)
        pred_power[S.sum(axis=1) == 0] = 0.0

        return A_mat, S, pred_power

    else:
        pred_priority = model(
            graph.x,
            graph.edge_index,
            graph.edge_weight,
        )
        pred_priority = pred_priority.squeeze(-1)[graph.train_mask].detach().cpu().numpy()

        A_mat = init_topL_clustering(beta, cfg)
        S = priority_greedy_schedule(beta, pilot, A_mat, pred_priority, cfg)

        p0 = np.full((cfg.n_ue,), 0.5 * float(cfg.pmax), dtype=np.float32)
        V = local_lmmse_combining(Hhat, A_mat, S, p0, cfg)
        C, n_eff = effective_coupling(H, V, A_mat, cfg)
        p = wmmse_power(C, n_eff, S, p0, cfg, iters=cfg.wmmse_iters)

        return A_mat, S, p.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_type", choices=["priority_power", "priority"], required=True)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--stats_from", type=str, required=True)

    ap.add_argument("--npz", type=str, default=None)
    ap.add_argument("--prefix", type=str, default=None)

    ap.add_argument("--out_json", type=str, required=True)
    ap.add_argument("--max_samples", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=20)

    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--topL_edges", type=int, default=8)
    ap.add_argument("--pmax", type=float, default=0.1)
    ap.add_argument("--residual_scale", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")

    args = ap.parse_args()

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    print(f">>> device: {device}")

    cfg = SimConfig(seed=args.seed)
    cfg.pmax = float(args.pmax)

    mu, sigma = load_stats(args.stats_from)
    model = load_model(args, device)

    files = resolve_files(args.npz, args.prefix)
    packs = load_flat(files)

    baseline_times = []
    gnn_infer_times = []
    gnn_alloc_times = []

    rng = np.random.default_rng(args.seed)

    count = 0

    for pack in packs:
        for i in range(pack["Ns"]):
            if count >= args.max_samples:
                break

            beta = pack["beta"][i]
            pilot = pack["pilot"][i]
            H = pack["H"][i]
            Hhat = pack["Hhat"][i]
            ue_pos = pack["ue_pos"][i]
            ap_pos = pack["ap_pos"][i]

            cfg.n_ap = int(beta.shape[0])
            cfg.n_ue = int(beta.shape[1])
            cfg.TopL = min(int(cfg.TopL), int(cfg.n_ap))

            graph = build_graph(beta, pilot, ue_pos, ap_pos, mu, sigma, args.topL_edges)

            # Warmup 不計時
            if count < args.warmup:
                _ = run_baseline1_simple(beta, pilot, H, Hhat, cfg, rng)
                _ = gnn_allocate(model, graph, beta, pilot, H, Hhat, cfg, args, device)
                count += 1
                continue

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            _ = run_baseline1_simple(beta, pilot, H, Hhat, cfg, rng)

            if device.type == "cuda":
                torch.cuda.synchronize()
            baseline_ms = (time.perf_counter() - t0) * 1000.0

            # Pure inference
            graph_d = graph.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            with torch.no_grad():
                if args.model_type == "priority_power":
                    base_power = build_base_power(
                        graph_d.x.shape[0],
                        graph_d.train_mask,
                        cfg.pmax,
                        device,
                    )
                    _ = model(graph_d.x, graph_d.edge_index, graph_d.edge_weight, base_power=base_power)
                else:
                    _ = model(graph_d.x, graph_d.edge_index, graph_d.edge_weight)

            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t1) * 1000.0

            # End-to-end GNN allocation
            if device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()

            _ = gnn_allocate(model, graph, beta, pilot, H, Hhat, cfg, args, device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            alloc_ms = (time.perf_counter() - t2) * 1000.0

            baseline_times.append(baseline_ms)
            gnn_infer_times.append(infer_ms)
            gnn_alloc_times.append(alloc_ms)

            count += 1

        if count >= args.max_samples:
            break

    result = {
        "model_type": args.model_type,
        "num_samples": len(baseline_times),
        "baseline_ms_mean": float(np.mean(baseline_times)),
        "baseline_ms_std": float(np.std(baseline_times)),
        "gnn_infer_ms_mean": float(np.mean(gnn_infer_times)),
        "gnn_infer_ms_std": float(np.std(gnn_infer_times)),
        "gnn_alloc_ms_mean": float(np.mean(gnn_alloc_times)),
        "gnn_alloc_ms_std": float(np.std(gnn_alloc_times)),
        "speedup_infer_vs_baseline": float(np.mean(baseline_times) / max(np.mean(gnn_infer_times), 1e-12)),
        "speedup_alloc_vs_baseline": float(np.mean(baseline_times) / max(np.mean(gnn_alloc_times), 1e-12)),
    }

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    print(f">>> saved: {args.out_json}")


if __name__ == "__main__":
    main()
