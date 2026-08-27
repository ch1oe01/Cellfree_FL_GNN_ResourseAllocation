import argparse
import csv
import glob
import json
import os
import time

import numpy as np


def pick_baseline_schedule(local_vars, S_pred=None):
    """
    自動尋找 Baseline 排程矩陣。

    優先尋找常見名稱；若找不到，則從區域變數中尋找
    與 S_pred 形狀相同、且不是預測排程的二維矩陣。
    """
    preferred_names = [
        "S_teacher",
        "S_true",
        "S_base",
        "S_gt",
        "S_label",
        "S_ref",
        "S_b1",
        "S_target",
        "S_np",
        "S_i",
        "S",
        "teacher_S",
        "baseline_S",
        "true_S",
        "label_S",
    ]

    for name in preferred_names:
        if name in local_vars:
            arr = local_vars[name]
            if S_pred is None:
                return arr
            try:
                if hasattr(arr, "shape") and tuple(arr.shape) == tuple(S_pred.shape):
                    return arr
            except Exception:
                pass

    if S_pred is not None:
        for name, arr in local_vars.items():
            lname = name.lower()

            if "pred" in lname:
                continue

            if not (
                lname == "s"
                or lname.startswith("s_")
                or lname.endswith("_s")
                or "sched" in lname
                or "schedule" in lname
            ):
                continue

            try:
                if hasattr(arr, "shape") and tuple(arr.shape) == tuple(S_pred.shape):
                    print(f">>> auto-picked baseline schedule variable: {name}")
                    return arr
            except Exception:
                pass

    print(">>> Available local variables:")
    for name, arr in local_vars.items():
        try:
            shape = getattr(arr, "shape", None)
            if shape is not None:
                print(f"    {name}: shape={shape}")
        except Exception:
            pass

    raise KeyError(
        "找不到 Baseline 排程矩陣。請檢查 eval_gnn_final.py 中 Baseline 排程矩陣名稱。"
    )


def compute_rb_assignment_match(S_pred, S_base):
    """
    RB 分配一致率。

    分母：Baseline 已排程的 UE 數量。
    分子：Baseline 已排程 UE 中，FL-GNN 也有排程，且分配到相同 RB 的 UE 數量。
    """
    S_pred = np.asarray(S_pred)
    S_base = np.asarray(S_base)

    base_sched = S_base.sum(axis=1) > 0
    pred_sched = S_pred.sum(axis=1) > 0

    if int(base_sched.sum()) == 0:
        return 0.0

    base_rb = np.argmax(S_base, axis=1)
    pred_rb = np.argmax(S_pred, axis=1)

    match = base_sched & pred_sched & (base_rb == pred_rb)

    return float(match[base_sched].mean())

import torch
from torch_geometric.data import Data

from src.sim.sim_config import SimConfig
from src.baselines.baseline1 import init_topL_clustering
from src.phy.common import (
    local_lmmse_combining,
    effective_coupling,
    wmmse_power,
    sum_rate,
)
from src.models.priority_gnn import PriorityGNN
from src.models.priority_power_gnn import PriorityPowerGNN


# ============================================================
# Basic helpers
# ============================================================

def load_stats(stats_from: str):
    d = np.load(stats_from)
    if "beta_mu_db" in d.files and "beta_sigma_db" in d.files:
        mu = float(d["beta_mu_db"])
        sigma = float(d["beta_sigma_db"])
    else:
        beta = d["beta"].astype(np.float32)
        beta_db = 10.0 * np.log10(beta + 1e-12)
        mu = float(np.mean(beta_db))
        sigma = float(np.std(beta_db))
    sigma = max(sigma, 1e-6)
    return mu, sigma


def normalize_01(x: np.ndarray, eps: float = 1e-12):
    x = x.astype(np.float32)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < eps:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mn) / (mx - mn + eps)).astype(np.float32)


def flatten_samplewise(arr: np.ndarray, sample_tail_dims: int):
    if arr.ndim < sample_tail_dims:
        raise ValueError(f"Array ndim={arr.ndim} < tail={sample_tail_dims}, shape={arr.shape}")

    if arr.ndim == sample_tail_dims:
        return arr.reshape((1,) + arr.shape)

    lead = int(np.prod(arr.shape[:-sample_tail_dims]))
    return arr.reshape((lead,) + arr.shape[-sample_tail_dims:])


def flatten_channel_array(arr: np.ndarray, A_dim: int, U_dim: int):
    """
    Support:
      [..., A, U, M]
      [..., A, U, M, F] -> center subcarrier
    """
    if arr.shape[-3] == A_dim and arr.shape[-2] == U_dim:
        return flatten_samplewise(arr, 3).astype(np.complex64)

    if arr.ndim >= 5 and arr.shape[-4] == A_dim and arr.shape[-3] == U_dim:
        flat = flatten_samplewise(arr, 4)
        fc = flat.shape[-1] // 2
        flat = flat[..., fc]
        return flat.astype(np.complex64)

    raise ValueError(f"Unsupported channel shape: {arr.shape}, A={A_dim}, U={U_dim}")


def flatten_positions(beta: np.ndarray, ue_pos: np.ndarray, ap_pos: np.ndarray):
    """
    beta can be:
      [N,A,U] or [N,T,A,U]
    ue_pos/ap_pos can be broadcasted across T.
    """
    if beta.ndim == 3:
        return flatten_samplewise(ue_pos, 2), flatten_samplewise(ap_pos, 2)

    if beta.ndim != 4:
        return flatten_samplewise(ue_pos, 2), flatten_samplewise(ap_pos, 2)

    N, T, A, U = beta.shape

    if ue_pos.ndim == 4:
        ue_pos_f = ue_pos.reshape(N * T, U, 3)
    elif ue_pos.ndim == 3:
        ue_pos_f = np.repeat(ue_pos[:, None, :, :], T, axis=1).reshape(N * T, U, 3)
    else:
        raise ValueError(f"Unsupported ue_pos shape: {ue_pos.shape}")

    if ap_pos.ndim == 4:
        ap_pos_f = ap_pos.reshape(N * T, A, 3)
    elif ap_pos.ndim == 3:
        ap_pos_f = np.repeat(ap_pos[:, None, :, :], T, axis=1).reshape(N * T, A, 3)
    else:
        raise ValueError(f"Unsupported ap_pos shape: {ap_pos.shape}")

    return ue_pos_f, ap_pos_f


def load_labeled_npz_flat(npz_path: str):
    d = np.load(npz_path)

    required = ["beta", "pilot", "ue_pos", "ap_pos", "H", "Hhat", "A", "S", "p", "sum_rate"]
    for k in required:
        if k not in d.files:
            raise KeyError(f"{npz_path} missing required field: {k}")

    beta = d["beta"]
    pilot = d["pilot"]
    ue_pos = d["ue_pos"]
    ap_pos = d["ap_pos"]
    H = d["H"]
    Hhat = d["Hhat"]
    A_all = d["A"]
    S_all = d["S"]
    p_all = d["p"]
    sr_all = d["sum_rate"]

    A_dim = beta.shape[-2]
    U_dim = beta.shape[-1]

    beta_f = flatten_samplewise(beta, 2).astype(np.float32)
    pilot_f = flatten_samplewise(pilot, 1).astype(np.int64)
    A_f = flatten_samplewise(A_all, 2).astype(np.int32)
    S_f = flatten_samplewise(S_all, 2).astype(np.int32)
    p_f = flatten_samplewise(p_all, 1).astype(np.float32)
    sr_f = sr_all.reshape(-1).astype(np.float32)

    H_f = flatten_channel_array(H, A_dim=A_dim, U_dim=U_dim)
    Hhat_f = flatten_channel_array(Hhat, A_dim=A_dim, U_dim=U_dim)

    ue_pos_f, ap_pos_f = flatten_positions(beta, ue_pos, ap_pos)

    Ns = beta_f.shape[0]
    assert pilot_f.shape[0] == Ns
    assert A_f.shape[0] == Ns
    assert S_f.shape[0] == Ns
    assert p_f.shape[0] == Ns
    assert H_f.shape[0] == Ns
    assert Hhat_f.shape[0] == Ns
    assert ue_pos_f.shape[0] == Ns
    assert ap_pos_f.shape[0] == Ns

    return {
        "path": npz_path,
        "beta": beta_f,
        "pilot": pilot_f,
        "ue_pos": ue_pos_f,
        "ap_pos": ap_pos_f,
        "H": H_f,
        "Hhat": Hhat_f,
        "A": A_f,
        "S": S_f,
        "p": p_f,
        "sum_rate": sr_f,
        "Ns": Ns,
    }


def resolve_eval_files(npz: str | None, prefix: str | None):
    files = []

    if npz is not None:
        files.append(npz)

    if prefix is not None:
        if "*" in prefix or "?" in prefix or "[" in prefix:
            files.extend(sorted(glob.glob(prefix)))
        else:
            files.extend(sorted(glob.glob(prefix + ".part*.npz")))

    files = sorted(list(dict.fromkeys(files)))

    if len(files) == 0:
        raise FileNotFoundError("No eval npz files found. Use --npz or --prefix.")

    return files


# ============================================================
# Graph + labels
# ============================================================

def build_priority_label(beta_AU: np.ndarray, A_UA: np.ndarray, S_UK: np.ndarray, scheduled_bonus: float):
    A, U = beta_AU.shape

    scheduled = (S_UK.sum(axis=1) > 0).astype(np.float32)

    cluster_gain = np.zeros((U,), dtype=np.float32)
    for u in range(U):
        aps = np.where(A_UA[u] == 1)[0]
        if aps.size == 0:
            cluster_gain[u] = float(np.max(beta_AU[:, u]))
        else:
            cluster_gain[u] = float(np.sum(beta_AU[aps, u]))

    gain_norm = normalize_01(cluster_gain)
    return (gain_norm + float(scheduled_bonus) * scheduled).astype(np.float32)


def build_graph_one(beta_AU, pilot_U, ue_pos_U3, ap_pos_A3, mu, sigma, topL_edges):
    A, U = beta_AU.shape
    num_nodes = A + U

    tau_p = int(np.max(pilot_U) + 1) if pilot_U.size > 0 else 1
    tau_p = max(tau_p, 1)

    x = np.zeros((num_nodes, 5), dtype=np.float32)

    x[:A, 0] = 0.0
    x[:A, 1:4] = ap_pos_A3 / 1000.0
    x[:A, 4] = 0.0

    x[A:, 0] = 1.0
    x[A:, 1:4] = ue_pos_U3 / 1000.0
    x[A:, 4] = pilot_U.astype(np.float32) / max(tau_p - 1, 1)

    beta_db = 10.0 * np.log10(beta_AU + 1e-12)
    z = (beta_db - float(mu)) / float(sigma)
    beta_w = 1.0 / (1.0 + np.exp(-z))
    beta_w = np.clip(beta_w, 1e-4, 1.0).astype(np.float32)

    topL_edges = max(1, min(int(topL_edges), A))

    edge_indices = []
    edge_weights = []

    for u in range(U):
        ap_idx = np.argsort(-beta_AU[:, u])[:topL_edges]
        ue_idx = A + u

        for a in ap_idx:
            w = float(beta_w[a, u])
            edge_indices.append([int(a), int(ue_idx)])
            edge_indices.append([int(ue_idx), int(a)])
            edge_weights.extend([w, w])

    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(edge_weights, dtype=torch.float32)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[A:] = True

    return Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        edge_weight=edge_weight,
        train_mask=train_mask,
    )


def build_base_power(num_nodes, ue_mask, pmax, mode="half", const_ratio=0.5, device="cpu"):
    base = torch.zeros((num_nodes,), dtype=torch.float32, device=device)

    if mode == "half":
        val = 0.5 * float(pmax)
    elif mode == "full":
        val = float(pmax)
    elif mode == "const":
        val = float(const_ratio) * float(pmax)
    else:
        raise ValueError("base_power_mode must be half/full/const")

    base[ue_mask] = float(val)
    return base


# ============================================================
# Decoder
# ============================================================

def build_proxy_kappa(beta: np.ndarray, A_mat: np.ndarray) -> np.ndarray:
    return (A_mat @ beta).astype(np.float32)


def priority_greedy_schedule(beta, pilot_id, A_mat, priority, K, Q, lambda_I, lambda_pc):
    U = A_mat.shape[0]
    kappa = build_proxy_kappa(beta, A_mat)

    groups = [[] for _ in range(K)]
    load = np.zeros((K,), dtype=np.int32)

    order = np.argsort(-priority)
    max_sched = min(U, K * Q)
    sched_users = order[:max_sched]

    def incr_cost(u, k):
        c = 0.0
        for v in groups[k]:
            base = float(kappa[u, v] + kappa[v, u])
            pc = float(lambda_pc * base) if pilot_id[u] == pilot_id[v] else 0.0
            c += float(lambda_I * base + pc)
        return c

    for u in sched_users:
        u = int(u)
        best_k = None
        best_val = None

        for k in range(K):
            if load[k] >= Q:
                continue

            val = incr_cost(u, k)
            if best_val is None or val < best_val:
                best_val = val
                best_k = k

        if best_k is None:
            continue

        groups[best_k].append(u)
        load[best_k] += 1

    S = np.zeros((U, K), dtype=np.int32)
    for k in range(K):
        for u in groups[k]:
            S[u, k] = 1

    return S


def schedule_proxy_score(
    S: np.ndarray,
    priority: np.ndarray,
    pilot_id: np.ndarray,
    kappa: np.ndarray,
    lambda_I: float,
    lambda_pc: float,
    priority_weight: float = 1.0,
    interf_weight: float = 1.0,
) -> float:
    """
    Higher is better.
    score = scheduled priority gain - intra-RB interference penalty.
    """
    U, K = S.shape
    scheduled = (S.sum(axis=1) > 0).astype(np.float32)

    score = float(priority_weight * np.sum(priority * scheduled))

    penalty = 0.0
    for k in range(K):
        users = np.where(S[:, k] == 1)[0]
        for i in range(len(users)):
            for j in range(i + 1, len(users)):
                u = int(users[i])
                v = int(users[j])
                base = float(kappa[u, v] + kappa[v, u])
                pc = float(lambda_pc * base) if pilot_id[u] == pilot_id[v] else 0.0
                penalty += float(lambda_I * base + pc)

    return score - float(interf_weight * penalty)


def local_repair_schedule(
    S_init: np.ndarray,
    beta: np.ndarray,
    pilot_id: np.ndarray,
    A_mat: np.ndarray,
    priority: np.ndarray,
    K: int,
    Q: int,
    lambda_I: float,
    lambda_pc: float,
    max_passes: int = 3,
    top_unscheduled: int = 8,
):
    """
    Local repair after greedy scheduling:
      1. Insert high-priority unscheduled UE if RB has capacity
      2. Move scheduled UE to another RB
      3. Swap high-priority unscheduled UE with lower-priority scheduled UE
    """
    S = S_init.copy().astype(np.int32)
    U = S.shape[0]
    kappa = build_proxy_kappa(beta, A_mat)

    def score_fn(S_now):
        return schedule_proxy_score(
            S=S_now,
            priority=priority,
            pilot_id=pilot_id,
            kappa=kappa,
            lambda_I=lambda_I,
            lambda_pc=lambda_pc,
            priority_weight=1.0,
            interf_weight=1.0,
        )

    best_score = score_fn(S)

    for _ in range(int(max_passes)):
        improved = False

        scheduled = np.where(S.sum(axis=1) > 0)[0]
        unscheduled = np.where(S.sum(axis=1) == 0)[0]
        unscheduled = unscheduled[np.argsort(-priority[unscheduled])]
        unscheduled = unscheduled[: int(top_unscheduled)]

        # 1. Insert
        for u in unscheduled:
            u = int(u)
            for k in range(K):
                if S[:, k].sum() >= Q:
                    continue

                S_try = S.copy()
                S_try[u, k] = 1

                sc = score_fn(S_try)
                if sc > best_score + 1e-9:
                    S = S_try
                    best_score = sc
                    improved = True

        # 2. Move
        scheduled = np.where(S.sum(axis=1) > 0)[0]
        for u in scheduled:
            u = int(u)
            k_old = int(np.argmax(S[u]))

            for k_new in range(K):
                if k_new == k_old:
                    continue
                if S[:, k_new].sum() >= Q:
                    continue

                S_try = S.copy()
                S_try[u, k_old] = 0
                S_try[u, k_new] = 1

                sc = score_fn(S_try)
                if sc > best_score + 1e-9:
                    S = S_try
                    best_score = sc
                    improved = True

        # 3. Swap
        scheduled = np.where(S.sum(axis=1) > 0)[0]
        unscheduled = np.where(S.sum(axis=1) == 0)[0]
        unscheduled = unscheduled[np.argsort(-priority[unscheduled])]
        unscheduled = unscheduled[: int(top_unscheduled)]

        for u_in in unscheduled:
            u_in = int(u_in)
            for u_out in scheduled:
                u_out = int(u_out)

                if priority[u_in] <= priority[u_out]:
                    continue

                k_out = int(np.argmax(S[u_out]))

                S_try = S.copy()
                S_try[u_out, k_out] = 0
                S_try[u_in, k_out] = 1

                sc = score_fn(S_try)
                if sc > best_score + 1e-9:
                    S = S_try
                    best_score = sc
                    improved = True

        if not improved:
            break

    dbg = {
        "repair_score": float(best_score),
        "repair_sched_ratio": float((S.sum(axis=1) > 0).mean()),
        "repair_idle_ratio": float((S.sum(axis=1) == 0).mean()),
    }

    return S.astype(np.int32), dbg


def priority_greedy_schedule_v2(
    beta: np.ndarray,
    pilot_id: np.ndarray,
    A_mat: np.ndarray,
    priority: np.ndarray,
    K: int,
    Q: int,
    lambda_I: float,
    lambda_pc: float,
    max_passes: int = 3,
    top_unscheduled: int = 8,
):
    """
    Greedy scheduling followed by local repair.
    """
    S0 = priority_greedy_schedule(
        beta=beta,
        pilot_id=pilot_id,
        A_mat=A_mat,
        priority=priority,
        K=K,
        Q=Q,
        lambda_I=lambda_I,
        lambda_pc=lambda_pc,
    )

    S1, dbg = local_repair_schedule(
        S_init=S0,
        beta=beta,
        pilot_id=pilot_id,
        A_mat=A_mat,
        priority=priority,
        K=K,
        Q=Q,
        lambda_I=lambda_I,
        lambda_pc=lambda_pc,
        max_passes=max_passes,
        top_unscheduled=top_unscheduled,
    )

    return S1, dbg


# ============================================================
# Model inference and physical evaluation
# ============================================================

def load_model(args, device):
    if args.model_type == "priority_power":
        model = PriorityPowerGNN(
            in_channels=5,
            hidden_channels=int(args.hidden),
            pmax=float(args.pmax),
            residual_scale=float(args.residual_scale),
        ).to(device)
    elif args.model_type == "priority":
        model = PriorityGNN(
            in_channels=5,
            hidden_channels=int(args.hidden),
        ).to(device)
    else:
        raise ValueError("model_type must be priority_power or priority")

    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def infer_one(model, graph, args, device):
    graph = graph.to(device)

    if args.model_type == "priority_power":
        base_power = build_base_power(
            num_nodes=int(graph.x.shape[0]),
            ue_mask=graph.train_mask,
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

        pred_priority = pred_priority.squeeze(-1) if pred_priority.ndim > 1 else pred_priority
        pred_power = pred_power.squeeze(-1) if pred_power.ndim > 1 else pred_power

    else:
        pred_priority = model(
            graph.x,
            graph.edge_index,
            graph.edge_weight,
        )
        pred_priority = pred_priority.squeeze(-1) if pred_priority.ndim > 1 else pred_priority
        pred_power = None

    ue_mask = graph.train_mask

    pri_u = pred_priority[ue_mask].detach().cpu().numpy().astype(np.float32)

    if pred_power is not None:
        p_u = pred_power[ue_mask].detach().cpu().numpy().astype(np.float32)
        p_u = np.clip(p_u, 0.0, float(args.pmax))
    else:
        p_u = None

    return pri_u, p_u


def corrcoef_safe(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2:
        return 0.0
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def eval_physical_one(beta, pilot, H, Hhat, baseline_A, baseline_S, baseline_p, baseline_sr,
                      pred_priority, pred_power, cfg, args):
    A_dim, U_dim = beta.shape
    cfg.n_ap = int(A_dim)
    cfg.n_ue = int(U_dim)

    if hasattr(cfg, "TopL"):
        cfg.TopL = min(int(cfg.TopL), int(A_dim))

    A_pred = init_topL_clustering(beta, cfg).astype(np.int32)

    if args.use_repair:
        S_pred, repair_dbg = priority_greedy_schedule_v2(
            beta=beta,
            pilot_id=pilot,
            A_mat=A_pred,
            priority=pred_priority,
            K=int(cfg.K),
            Q=int(cfg.Q),
            lambda_I=float(cfg.lambda_I),
            lambda_pc=float(cfg.lambda_pc),
            max_passes=int(args.repair_passes),
            top_unscheduled=int(args.repair_top_unscheduled),
        )
        S_pred = S_pred.astype(np.int32)
    else:
        repair_dbg = {
            "repair_score": 0.0,
            "repair_sched_ratio": 0.0,
            "repair_idle_ratio": 0.0,
        }
        S_pred = priority_greedy_schedule(
            beta=beta,
            pilot_id=pilot,
            A_mat=A_pred,
            priority=pred_priority,
            K=int(cfg.K),
            Q=int(cfg.Q),
            lambda_I=float(cfg.lambda_I),
            lambda_pc=float(cfg.lambda_pc),
        ).astype(np.int32)

    if args.model_type == "priority_power":
        p_eval = pred_power.copy().astype(np.float32)
        p_eval = np.clip(p_eval, 0.0, float(cfg.pmax))
        p_eval[S_pred.sum(axis=1) == 0] = 0.0
    else:
        # Priority-only: use WMMSE power after predicted scheduling.
        p0 = np.full((U_dim,), 0.5 * float(cfg.pmax), dtype=np.float32)
        V0 = local_lmmse_combining(Hhat, A_pred, S_pred, p0, cfg)
        C0, n0 = effective_coupling(H, V0, A_pred, cfg)
        p_eval = wmmse_power(C0, n0, S_pred, p0, cfg, iters=int(cfg.wmmse_iters)).astype(np.float32)

    V = local_lmmse_combining(Hhat, A_pred, S_pred, p_eval, cfg)
    C, n_eff = effective_coupling(H, V, A_pred, cfg)
    gnn_sr = float(sum_rate(C, n_eff, S_pred, p_eval, cfg))

    sched_match_all = float(np.mean(S_pred == baseline_S))
    sched_user_match = float(np.mean((S_pred.sum(axis=1) > 0) == (baseline_S.sum(axis=1) > 0)))

    baseline_sched = baseline_S.sum(axis=1) > 0
    pred_sched = S_pred.sum(axis=1) > 0

    power_mae_all = float(np.mean(np.abs(p_eval - baseline_p)))
    if np.any(baseline_sched):
        power_mae_baseline_sched = float(np.mean(np.abs(p_eval[baseline_sched] - baseline_p[baseline_sched])))
    else:
        power_mae_baseline_sched = 0.0

    if np.any(pred_sched):
        power_mae_pred_sched = float(np.mean(np.abs(p_eval[pred_sched] - baseline_p[pred_sched])))
    else:
        power_mae_pred_sched = 0.0

    return {
        "baseline_sr": float(baseline_sr),
        "gnn_sr": float(gnn_sr),
        "sr_ratio": float(gnn_sr / max(float(baseline_sr), 1e-12)),
        "sched_match_all": sched_match_all,
        "rb_assignment_match": float(compute_rb_assignment_match(S_pred, pick_baseline_schedule(locals(), S_pred))),
        "sched_user_match": sched_user_match,
        "power_mae_all": power_mae_all,
        "power_mae_baseline_sched": power_mae_baseline_sched,
        "power_mae_pred_sched": power_mae_pred_sched,
        "pred_sched_ratio": float(pred_sched.mean()),
        "pred_total_scheduled": float(S_pred.sum()),
        "pred_max_rb_load": float(S_pred.sum(axis=0).max()),
        "pred_rb_capacity_ok": float(S_pred.sum(axis=0).max() <= int(cfg.Q)),
        "baseline_sched_ratio": float(baseline_sched.mean()),
    }


def summarize(rows):
    keys = rows[0].keys()
    out = {}

    for k in keys:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except Exception:
                pass

        if len(vals) > 0:
            out[k + "_mean"] = float(np.mean(vals))
            out[k + "_std"] = float(np.std(vals))

    return out


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model_type", choices=["priority_power", "priority"], required=True)
    ap.add_argument("--checkpoint", type=str, required=True)

    ap.add_argument("--npz", type=str, default=None, help="single labeled npz, e.g. static val")
    ap.add_argument("--prefix", type=str, default=None, help="trajectory prefix, e.g. ./cf_data/traj/val/traj_val_b1_2000")

    ap.add_argument("--stats_from", type=str, required=True)
    ap.add_argument("--out_csv", type=str, required=True)
    ap.add_argument("--out_json", type=str, required=True)

    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--topL_edges", type=int, default=8)
    ap.add_argument("--use_repair", action="store_true", help="use greedy decoder with local repair")
    ap.add_argument("--repair_passes", type=int, default=3)
    ap.add_argument("--repair_top_unscheduled", type=int, default=8)
    ap.add_argument("--scheduled_bonus", type=float, default=1.0)

    ap.add_argument("--pmax", type=float, default=0.1)
    ap.add_argument("--residual_scale", type=float, default=0.35)
    ap.add_argument("--base_power_mode", choices=["half", "full", "const"], default="half")
    ap.add_argument("--base_power_value", type=float, default=0.5)

    ap.add_argument("--max_samples", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")

    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    print(f">>> device: {device}")

    files = resolve_eval_files(args.npz, args.prefix)
    print(f">>> eval files: {len(files)}")
    for f in files:
        print("   ", f)

    mu, sigma = load_stats(args.stats_from)
    print(f">>> stats: mu={mu:.3f}, sigma={sigma:.3f}")

    model = load_model(args, device)

    cfg = SimConfig(seed=args.seed)
    cfg.pmax = float(args.pmax)

    rows = []
    sample_counter = 0

    t_all0 = time.perf_counter()

    for file_idx, f in enumerate(files):
        pack = load_labeled_npz_flat(f)
        Ns = int(pack["Ns"])
        print(f">>> evaluating {f} | samples={Ns}")

        for i in range(Ns):
            if args.max_samples > 0 and sample_counter >= args.max_samples:
                break

            beta = pack["beta"][i]
            pilot = pack["pilot"][i]
            ue_pos = pack["ue_pos"][i]
            ap_pos = pack["ap_pos"][i]
            H = pack["H"][i]
            Hhat = pack["Hhat"][i]
            baseline_A = pack["A"][i]
            baseline_S = pack["S"][i]
            baseline_p = pack["p"][i]
            baseline_sr = pack["sum_rate"][i]

            y_pri = build_priority_label(
                beta_AU=beta,
                A_UA=baseline_A,
                S_UK=baseline_S,
                scheduled_bonus=float(args.scheduled_bonus),
            )

            graph = build_graph_one(
                beta_AU=beta,
                pilot_U=pilot,
                ue_pos_U3=ue_pos,
                ap_pos_A3=ap_pos,
                mu=mu,
                sigma=sigma,
                topL_edges=int(args.topL_edges),
            )

            t0 = time.perf_counter()
            pred_pri, pred_p = infer_one(model, graph, args, device)
            infer_ms = (time.perf_counter() - t0) * 1000.0

            pri_mae = float(np.mean(np.abs(pred_pri - y_pri)))
            pri_mse = float(np.mean((pred_pri - y_pri) ** 2))
            pri_corr = corrcoef_safe(pred_pri, y_pri)

            phys = eval_physical_one(
                beta=beta,
                pilot=pilot,
                H=H,
                Hhat=Hhat,
                baseline_A=baseline_A,
                baseline_S=baseline_S,
                baseline_p=baseline_p,
                baseline_sr=baseline_sr,
                pred_priority=pred_pri,
                pred_power=pred_p,
                cfg=cfg,
                args=args,
            )

            row = {
                "file": os.path.basename(f),
                "file_idx": file_idx,
                "sample_idx": i,
                "global_idx": sample_counter,
                "A": int(beta.shape[0]),
                "U": int(beta.shape[1]),
                "infer_ms": float(infer_ms),
                "priority_mae": pri_mae,
                "priority_mse": pri_mse,
                "priority_corr": pri_corr,
            }
            row.update(phys)

            rows.append(row)
            sample_counter += 1

        if args.max_samples > 0 and sample_counter >= args.max_samples:
            break

    total_sec = time.perf_counter() - t_all0

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)

    with open(args.out_csv, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(rows)
    summary["num_samples"] = len(rows)
    summary["total_eval_sec"] = float(total_sec)
    summary["model_type"] = args.model_type
    summary["checkpoint"] = args.checkpoint

    with open(args.out_json, "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\n========== FINAL EVAL SUMMARY ==========")
    print(json.dumps(summary, indent=2))
    print(f">>> saved per-sample CSV: {args.out_csv}")
    print(f">>> saved summary JSON : {args.out_json}")


if __name__ == "__main__":
    main()
