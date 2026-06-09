# evaluate_gnn_fl.py
import argparse
import csv
import glob
import os
import random
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from src.sim.sim_config import SimConfig
from src.models.priority_gnn import PriorityGNN
from src.models.priority_power_gnn import PriorityPowerGNN
from src.phy.common import (
    local_lmmse_combining,
    effective_coupling,
    wmmse_power,
    sum_rate,
)


# ============================================================
# Basic utilities
# ============================================================

def set_seed(seed: int = 1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_npz_files(path_or_prefix: str) -> List[str]:
    """
    支援兩種輸入：

    1. 單一檔案:
       ./cf_data/labeled/b1_static_test_N2000_seed9999.npz

    2. Traj prefix:
       ./cf_data/traj_labeled/b1_traj_test_N2000_T10
       會自動找:
       ./cf_data/traj_labeled/b1_traj_test_N2000_T10.part*.npz
    """
    if path_or_prefix.endswith(".npz"):
        files = [path_or_prefix]
    elif "*" in path_or_prefix or "?" in path_or_prefix or "[" in path_or_prefix:
        files = sorted(glob.glob(path_or_prefix))
    else:
        files = sorted(glob.glob(path_or_prefix + ".part*.npz"))

    if len(files) == 0:
        raise FileNotFoundError(f"No npz files found for: {path_or_prefix}")

    return files


def load_npz_stats(stats_from: str):
    d = np.load(stats_from)

    if "beta_mu_db" in d.files and "beta_sigma_db" in d.files:
        mu = float(d["beta_mu_db"])
        sigma = float(d["beta_sigma_db"])
    else:
        beta = d["beta"].astype(np.float32)
        beta_db = 10.0 * np.log10(beta + 1e-12)
        mu = float(beta_db.mean())
        sigma = float(beta_db.std() + 1e-6)

    sigma = max(float(sigma), 1e-6)
    return mu, sigma


def _normalize_01(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = x.astype(np.float32)
    mn = float(np.min(x))
    mx = float(np.max(x))

    if mx - mn < eps:
        return np.zeros_like(x, dtype=np.float32)

    return ((x - mn) / (mx - mn + eps)).astype(np.float32)


def flatten_samplewise(arr: np.ndarray, sample_tail_dims: int):
    """
    把 leading dimensions 攤平成 sample 維度。

    Static:
      beta [N,A,U] -> [N,A,U]

    Traj:
      beta [N,T,A,U] -> [N*T,A,U]
    """
    if arr.ndim < sample_tail_dims:
        raise ValueError(
            f"Array ndim={arr.ndim} smaller than sample_tail_dims={sample_tail_dims}, "
            f"shape={arr.shape}"
        )

    if arr.ndim == sample_tail_dims:
        return arr.reshape((1,) + arr.shape)

    lead = int(np.prod(arr.shape[:-sample_tail_dims]))
    return arr.reshape((lead,) + arr.shape[-sample_tail_dims:])


def flatten_positions_for_traj(
    beta: np.ndarray,
    ue_pos: np.ndarray,
    ap_pos: np.ndarray,
):
    """
    處理 static / traj 的 UE/AP 位置。

    Static:
      beta   [N,A,U]
      ue_pos [N,U,3]
      ap_pos [N,A,3]

    Traj:
      beta   [N,T,A,U]
      ue_pos [N,T,U,3]
      ap_pos [N,A,3] or [N,T,A,3]
    """
    if beta.ndim == 3:
        return ue_pos, ap_pos

    if beta.ndim != 4:
        raise ValueError(f"Unsupported beta shape for positions: {beta.shape}")

    N, T, A, U = beta.shape

    if ue_pos.ndim == 4:
        ue_pos_f = ue_pos.reshape(N * T, U, 3)
    elif ue_pos.ndim == 3:
        ue_pos_expand = np.repeat(ue_pos[:, None, :, :], T, axis=1)
        ue_pos_f = ue_pos_expand.reshape(N * T, U, 3)
    else:
        raise ValueError(f"Unsupported ue_pos shape: {ue_pos.shape}")

    if ap_pos.ndim == 4:
        ap_pos_f = ap_pos.reshape(N * T, A, 3)
    elif ap_pos.ndim == 3:
        ap_pos_expand = np.repeat(ap_pos[:, None, :, :], T, axis=1)
        ap_pos_f = ap_pos_expand.reshape(N * T, A, 3)
    else:
        raise ValueError(f"Unsupported ap_pos shape: {ap_pos.shape}")

    return ue_pos_f, ap_pos_f


def flatten_channel_array(
    arr: np.ndarray,
    name: str,
    A_dim: int,
    U_dim: int,
):
    """
    H/Hhat 支援：

    Static narrowband:
      [N,A,U,M] -> [N,A,U,M]

    Traj narrowband:
      [N,T,A,U,M] -> [N*T,A,U,M]

    Static full OFDM:
      [N,A,U,M,F] -> [N,A,U,M] center subcarrier

    Traj full OFDM:
      [N,T,A,U,M,F] -> [N*T,A,U,M] center subcarrier
    """
    if arr.ndim < 4:
        raise ValueError(f"Unsupported {name} shape: {arr.shape}")

    # narrowband: [..., A, U, M]
    if arr.shape[-3] == A_dim and arr.shape[-2] == U_dim:
        flat = flatten_samplewise(arr, 3)
        return flat.astype(np.complex64)

    # full OFDM: [..., A, U, M, F]
    if arr.ndim >= 5 and arr.shape[-4] == A_dim and arr.shape[-3] == U_dim:
        flat = flatten_samplewise(arr, 4)
        center_f = flat.shape[-1] // 2
        flat = flat[..., center_f]
        return flat.astype(np.complex64)

    raise ValueError(
        f"Unsupported {name} shape: {arr.shape}, "
        f"expected [...,A,U,M] or [...,A,U,M,F], A={A_dim}, U={U_dim}"
    )


# ============================================================
# Graph building
# ============================================================

def build_priority_labels(
    beta_AU: np.ndarray,
    A_UA: np.ndarray,
    S_UK: np.ndarray,
    scheduled_bonus: float = 1.0,
):
    """
    priority_u = normalized_cluster_gain_u + scheduled_bonus * scheduled_u
    """
    A, U = beta_AU.shape

    scheduled = (S_UK.sum(axis=1) > 0).astype(np.float32)

    if A_UA.shape != (U, A):
        raise ValueError(f"A shape mismatch: got {A_UA.shape}, expected {(U, A)}")

    cluster_gain = np.zeros((U,), dtype=np.float32)

    for u in range(U):
        aps = np.where(A_UA[u] == 1)[0]
        if aps.size == 0:
            cluster_gain[u] = float(np.max(beta_AU[:, u]))
        else:
            cluster_gain[u] = float(np.sum(beta_AU[aps, u]))

    gain_norm = _normalize_01(cluster_gain)
    y_priority = gain_norm + float(scheduled_bonus) * scheduled

    return y_priority.astype(np.float32)


def build_graph_from_sample(
    beta_i: np.ndarray,
    pilot_i: np.ndarray,
    ue_pos_i: np.ndarray,
    ap_pos_i: np.ndarray,
    A_i: np.ndarray,
    S_i: np.ndarray,
    p_i: np.ndarray,
    mu: float,
    sigma: float,
    topL_edges: int,
    scheduled_bonus: float,
):
    """
    建立單一 PyG graph。
    """
    A, U = beta_i.shape
    num_nodes = A + U

    x = np.zeros((num_nodes, 5), dtype=np.float32)

    # AP nodes
    x[:A, 0] = 0.0
    x[:A, 1:4] = ap_pos_i / 1000.0
    x[:A, 4] = 0.0

    # UE nodes
    x[A:, 0] = 1.0
    x[A:, 1:4] = ue_pos_i / 1000.0

    tau_p = int(np.max(pilot_i) + 1) if pilot_i.size > 0 else 1
    tau_p = max(tau_p, 1)

    x[A:, 4] = (pilot_i.astype(np.float32) / max(tau_p - 1, 1)).astype(np.float32)

    beta_db = 10.0 * np.log10(beta_i + 1e-12)
    z = (beta_db - float(mu)) / max(float(sigma), 1e-6)
    beta_w = 1.0 / (1.0 + np.exp(-z))
    beta_w = np.clip(beta_w, 1e-4, 1.0).astype(np.float32)

    topL_edges = max(1, min(int(topL_edges), A))

    edge_indices = []
    edge_weights = []

    for u in range(U):
        ap_idx = np.argsort(-beta_i[:, u])[:topL_edges]
        ue_idx = A + u

        for a in ap_idx:
            w = float(beta_w[a, u])
            edge_indices.append([int(a), int(ue_idx)])
            edge_indices.append([int(ue_idx), int(a)])
            edge_weights.extend([w, w])

    if len(edge_indices) == 0:
        raise RuntimeError("Graph has zero edges.")

    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(edge_weights, dtype=torch.float32)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[A:] = True

    scheduled_mask = torch.zeros(num_nodes, dtype=torch.bool)
    scheduled_mask[A:] = torch.tensor((S_i.sum(axis=1) > 0), dtype=torch.bool)

    y_priority_ue = build_priority_labels(
        beta_AU=beta_i,
        A_UA=A_i,
        S_UK=S_i,
        scheduled_bonus=float(scheduled_bonus),
    )

    y_priority = np.zeros((num_nodes,), dtype=np.float32)
    y_priority[A:] = y_priority_ue

    y_power = np.zeros((num_nodes,), dtype=np.float32)
    y_power[A:] = p_i.astype(np.float32)

    data = Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        edge_weight=edge_weight,
        train_mask=train_mask,
        scheduled_mask=scheduled_mask,
        y_priority=torch.tensor(y_priority, dtype=torch.float32),
        y_power=torch.tensor(y_power, dtype=torch.float32),
    )

    return data


def load_labeled_samples(
    files: List[str],
    stats_from: str,
):
    """
    讀取 labeled static/traj npz，攤平成 sample-wise arrays。
    """
    mu, sigma = load_npz_stats(stats_from)

    all_beta = []
    all_pilot = []
    all_ue_pos = []
    all_ap_pos = []
    all_H = []
    all_Hhat = []
    all_A = []
    all_S = []
    all_p = []
    all_sr = []

    for path in files:
        print(f">>> loading test npz: {path}")

        d = np.load(path)

        required = [
            "beta",
            "pilot",
            "ue_pos",
            "ap_pos",
            "H",
            "Hhat",
            "A",
            "S",
            "p",
            "sum_rate",
        ]

        for key in required:
            if key not in d.files:
                raise KeyError(f"{path} missing required key: {key}")

        beta = d["beta"]
        pilot = d["pilot"]
        ue_pos = d["ue_pos"]
        ap_pos = d["ap_pos"]
        H = d["H"]
        Hhat = d["Hhat"]
        A_lab = d["A"]
        S_lab = d["S"]
        p_lab = d["p"]
        sr_lab = d["sum_rate"]

        beta_f = flatten_samplewise(beta, 2)
        pilot_f = flatten_samplewise(pilot, 1)
        ue_pos_f = flatten_samplewise(ue_pos, 2)
        A_f = flatten_samplewise(A_lab, 2)
        S_f = flatten_samplewise(S_lab, 2)
        p_f = flatten_samplewise(p_lab, 1)
        sr_f = np.asarray(sr_lab).reshape(-1).astype(np.float32)

        A_dim = beta.shape[-2]
        U_dim = beta.shape[-1]

        H_f = flatten_channel_array(H, "H", A_dim=A_dim, U_dim=U_dim)
        Hhat_f = flatten_channel_array(Hhat, "Hhat", A_dim=A_dim, U_dim=U_dim)

        _, ap_pos_f = flatten_positions_for_traj(beta, ue_pos, ap_pos)

        Ns = beta_f.shape[0]

        if not (
            beta_f.shape[0]
            == pilot_f.shape[0]
            == ue_pos_f.shape[0]
            == ap_pos_f.shape[0]
            == H_f.shape[0]
            == Hhat_f.shape[0]
            == A_f.shape[0]
            == S_f.shape[0]
            == p_f.shape[0]
            == sr_f.shape[0]
        ):
            raise ValueError(
                f"Flatten count mismatch in {path}: "
                f"beta={beta_f.shape[0]}, pilot={pilot_f.shape[0]}, "
                f"ue_pos={ue_pos_f.shape[0]}, ap_pos={ap_pos_f.shape[0]}, "
                f"H={H_f.shape[0]}, Hhat={Hhat_f.shape[0]}, "
                f"A={A_f.shape[0]}, S={S_f.shape[0]}, p={p_f.shape[0]}, sr={sr_f.shape[0]}"
            )

        print(f"    flattened samples: {Ns}")

        all_beta.append(beta_f)
        all_pilot.append(pilot_f)
        all_ue_pos.append(ue_pos_f)
        all_ap_pos.append(ap_pos_f)
        all_H.append(H_f)
        all_Hhat.append(Hhat_f)
        all_A.append(A_f)
        all_S.append(S_f)
        all_p.append(p_f)
        all_sr.append(sr_f)

    out = {
        "beta": np.concatenate(all_beta, axis=0),
        "pilot": np.concatenate(all_pilot, axis=0),
        "ue_pos": np.concatenate(all_ue_pos, axis=0),
        "ap_pos": np.concatenate(all_ap_pos, axis=0),
        "H": np.concatenate(all_H, axis=0),
        "Hhat": np.concatenate(all_Hhat, axis=0),
        "A": np.concatenate(all_A, axis=0),
        "S": np.concatenate(all_S, axis=0),
        "p": np.concatenate(all_p, axis=0),
        "sum_rate": np.concatenate(all_sr, axis=0),
        "mu": mu,
        "sigma": sigma,
    }

    print(f">>> total evaluation samples: {out['beta'].shape[0]}")
    return out


# ============================================================
# Schedule decoder
# ============================================================

def build_proxy_kappa(beta: np.ndarray, A_mat: np.ndarray) -> np.ndarray:
    """
    kappa[u,v] = sum_{a in cluster(u)} beta[a,v]
    """
    return (A_mat @ beta).astype(np.float32)


def priority_greedy_schedule(
    beta: np.ndarray,
    pilot_id: np.ndarray,
    A_mat: np.ndarray,
    priority: np.ndarray,
    K: int,
    Q: int,
    lambda_I: float,
    lambda_pc: float,
):
    """
    用 priority score 進行 greedy scheduling。

    注意：
      此函式會選 priority 最大的 min(U, K*Q) 個 UE，
      所以 overloaded case 下即使所有 priority score < 1，
      仍然會選出 K*Q 個 UE。
    """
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


# ============================================================
# Metrics
# ============================================================

def corrcoef_safe(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a).astype(np.float64)
    b = np.asarray(b).astype(np.float64)

    if a.size < 2:
        return 0.0

    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0

    return float(np.corrcoef(a, b)[0, 1])


def build_base_power_tensor(
    num_nodes: int,
    ue_mask: torch.Tensor,
    pmax: float,
    mode: str,
    const_ratio: float,
    device,
):
    base = torch.zeros((num_nodes,), dtype=torch.float32, device=device)

    if mode == "half":
        val = 0.5 * float(pmax)
    elif mode == "full":
        val = 1.0 * float(pmax)
    elif mode == "const":
        val = float(const_ratio) * float(pmax)
    else:
        raise ValueError("base_power_mode must be one of: half, full, const")

    base[ue_mask] = float(val)
    return base


def compute_sr_for_prediction(
    beta_i: np.ndarray,
    pilot_i: np.ndarray,
    H_i: np.ndarray,
    Hhat_i: np.ndarray,
    A_i: np.ndarray,
    S_pred: np.ndarray,
    p_init: np.ndarray,
    cfg: SimConfig,
    mode: str,
):
    """
    mode:
      direct : 直接用 p_init 算 SR
      wmmse  : 先以 p_init 為初始值做 WMMSE，再算 SR
    """
    try:
        if mode == "wmmse":
            V = local_lmmse_combining(Hhat_i, A_i, S_pred, p_init, cfg)
            C, n_eff = effective_coupling(H_i, V, A_i, cfg)

            p_new = wmmse_power(
                C=C,
                n_eff=n_eff,
                S=S_pred,
                p_init=p_init,
                cfg=cfg,
                iters=int(cfg.wmmse_iters),
            )

            V = local_lmmse_combining(Hhat_i, A_i, S_pred, p_new, cfg)
            C, n_eff = effective_coupling(H_i, V, A_i, cfg)
            sr = sum_rate(C, n_eff, S_pred, p_new, cfg)

            return float(sr)

        if mode == "direct":
            V = local_lmmse_combining(Hhat_i, A_i, S_pred, p_init, cfg)
            C, n_eff = effective_coupling(H_i, V, A_i, cfg)
            sr = sum_rate(C, n_eff, S_pred, p_init, cfg)

            return float(sr)

        raise ValueError("sr_compute_mode must be direct or wmmse")

    except Exception as e:
        print(f"[Warning] SR computation failed: {e}")
        return float("nan")


# ============================================================
# Main evaluation
# ============================================================

def evaluate(args):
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
    teacher_sr_all = samples["sum_rate"]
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

    if args.max_samples > 0:
        Ns = min(Ns, int(args.max_samples))
        print(f">>> max_samples enabled: {Ns}")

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

    priority_losses = []
    priority_mse_list = []
    priority_mae_list = []
    priority_corr_list = []

    pred_sched_ratios = []
    true_sched_ratios = []

    admission_precision_list = []
    admission_recall_list = []
    admission_jaccard_list = []

    power_mae_all_list = []
    power_rmse_all_list = []
    power_mae_sched_list = []
    power_rmse_sched_list = []

    gnn_sr_list = []
    teacher_sr_list = []

    schedule_match_list = []

    # Per-sample detail rows for Sum-rate CDF.
    detail_rows = []

    with torch.no_grad():
        for i in range(Ns):
            beta_i = beta_all[i]
            pilot_i = pilot_all[i]
            ue_pos_i = ue_pos_all[i]
            ap_pos_i = ap_pos_all[i]
            H_i = H_all[i]
            Hhat_i = Hhat_all[i]
            A_i = A_all[i].astype(np.int32)
            S_true_i = S_all[i].astype(np.int32)
            p_true_i = p_all[i].astype(np.float32)
            teacher_sr_i = float(teacher_sr_all[i])

            graph = build_graph_from_sample(
                beta_i=beta_i,
                pilot_i=pilot_i,
                ue_pos_i=ue_pos_i,
                ap_pos_i=ap_pos_i,
                A_i=A_i,
                S_i=S_true_i,
                p_i=p_true_i,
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

                pred_power = None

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

                pred_priority = pred_priority.squeeze(-1) if pred_priority.ndim > 1 else pred_priority
                pred_power = pred_power.squeeze(-1) if pred_power.ndim > 1 else pred_power

            pred_pri_u = pred_priority[ue_mask]
            true_pri_u = graph.y_priority[ue_mask]

            loss_pri = F.smooth_l1_loss(pred_pri_u, true_pri_u)

            pred_pri_np = pred_pri_u.detach().cpu().numpy()
            true_pri_np = true_pri_u.detach().cpu().numpy()

            priority_loss_i = float(loss_pri.item())
            priority_mse_i = float(np.mean((pred_pri_np - true_pri_np) ** 2))
            priority_mae_i = float(np.mean(np.abs(pred_pri_np - true_pri_np)))
            priority_corr_i = float(corrcoef_safe(pred_pri_np, true_pri_np))

            priority_losses.append(priority_loss_i)
            priority_mse_list.append(priority_mse_i)
            priority_mae_list.append(priority_mae_i)
            priority_corr_list.append(priority_corr_i)

            # ------------------------------------------------------------
            # Decode schedule from predicted priority
            # ------------------------------------------------------------
            S_pred = priority_greedy_schedule(
                beta=beta_i,
                pilot_id=pilot_i,
                A_mat=A_i,
                priority=pred_pri_np,
                K=int(cfg.K),
                Q=int(cfg.Q),
                lambda_I=float(cfg.lambda_I),
                lambda_pc=float(cfg.lambda_pc),
            )

            # ------------------------------------------------------------
            # Correct scheduling metrics
            # ------------------------------------------------------------
            pred_scheduled = S_pred.sum(axis=1) > 0
            true_scheduled = S_true_i.sum(axis=1) > 0

            pred_sched_ratio_i = float(pred_scheduled.mean())
            true_sched_ratio_i = float(true_scheduled.mean())

            pred_sched_ratios.append(pred_sched_ratio_i)
            true_sched_ratios.append(true_sched_ratio_i)

            schedule_match = float(np.mean(S_pred == S_true_i))
            schedule_match_list.append(schedule_match)

            common = np.logical_and(pred_scheduled, true_scheduled).sum()
            union = np.logical_or(pred_scheduled, true_scheduled).sum()

            pred_count = pred_scheduled.sum()
            true_count = true_scheduled.sum()

            admission_precision = float(common / max(pred_count, 1))
            admission_recall = float(common / max(true_count, 1))
            admission_jaccard = float(common / max(union, 1))

            admission_precision_list.append(admission_precision)
            admission_recall_list.append(admission_recall)
            admission_jaccard_list.append(admission_jaccard)

            # ------------------------------------------------------------
            # Power metrics and SR mode
            # ------------------------------------------------------------
            power_mae_all_i = float("nan")
            power_rmse_all_i = float("nan")
            power_mae_sched_i = float("nan")
            power_rmse_sched_i = float("nan")

            if args.model_type == "priority_power":
                pred_power_u = pred_power[ue_mask].detach().cpu().numpy().astype(np.float32)
                true_power_u = p_true_i.astype(np.float32)

                diff_all = pred_power_u - true_power_u
                power_mae_all_i = float(np.mean(np.abs(diff_all)))
                power_rmse_all_i = float(np.sqrt(np.mean(diff_all ** 2)))

                power_mae_all_list.append(power_mae_all_i)
                power_rmse_all_list.append(power_rmse_all_i)

                sched = true_scheduled
                if np.any(sched):
                    diff_sched = pred_power_u[sched] - true_power_u[sched]
                    power_mae_sched_i = float(np.mean(np.abs(diff_sched)))
                    power_rmse_sched_i = float(np.sqrt(np.mean(diff_sched ** 2)))
                else:
                    power_mae_sched_i = 0.0
                    power_rmse_sched_i = 0.0

                power_mae_sched_list.append(power_mae_sched_i)
                power_rmse_sched_list.append(power_rmse_sched_i)

                if args.sr_power_mode == "pred":
                    p_for_sr = pred_power_u
                    sr_mode = "direct"

                elif args.sr_power_mode == "teacher":
                    p_for_sr = p_true_i
                    sr_mode = "direct"

                elif args.sr_power_mode == "wmmse":
                    p_for_sr = np.clip(pred_power_u, 0.0, float(cfg.pmax)).astype(np.float32)
                    sr_mode = "wmmse"

                else:
                    raise ValueError("sr_power_mode must be pred, teacher, or wmmse")

            else:
                if args.sr_power_mode == "teacher":
                    p_for_sr = p_true_i
                    sr_mode = "direct"

                elif args.sr_power_mode == "half":
                    p_for_sr = np.full((U_dim,), 0.5 * float(cfg.pmax), dtype=np.float32)
                    sr_mode = "direct"

                elif args.sr_power_mode == "wmmse":
                    p_for_sr = np.full((U_dim,), 0.5 * float(cfg.pmax), dtype=np.float32)
                    sr_mode = "wmmse"

                else:
                    raise ValueError(
                        "For model_type=priority, sr_power_mode must be teacher, half, or wmmse"
                    )

            if args.skip_sr:
                gnn_sr = float("nan")
            else:
                gnn_sr = compute_sr_for_prediction(
                    beta_i=beta_i,
                    pilot_i=pilot_i,
                    H_i=H_i,
                    Hhat_i=Hhat_i,
                    A_i=A_i,
                    S_pred=S_pred,
                    p_init=p_for_sr,
                    cfg=cfg,
                    mode=sr_mode,
                )

            gnn_sr_list.append(gnn_sr)
            teacher_sr_list.append(teacher_sr_i)

            if np.isfinite(gnn_sr) and np.isfinite(teacher_sr_i):
                sr_gap_i = float(gnn_sr - teacher_sr_i)
                sr_ratio_i = float(gnn_sr / teacher_sr_i) if teacher_sr_i > 0 else float("nan")
            else:
                sr_gap_i = float("nan")
                sr_ratio_i = float("nan")

            detail_rows.append({
                "sample_id": int(i),
                "dataset": args.dataset_name,
                "model_name": args.model_name,
                "model_type": args.model_type,
                "split_mode": args.split_mode,
                "test_data": args.test_data,
                "model_path": args.model_path,

                # CDF required columns
                "teacher_sr": float(teacher_sr_i),
                "gnn_sr": float(gnn_sr),
                "sr_gap": sr_gap_i,
                "sr_ratio": sr_ratio_i,

                # Additional per-sample metrics
                "priority_loss": priority_loss_i,
                "priority_mse": priority_mse_i,
                "priority_mae": priority_mae_i,
                "priority_corr": priority_corr_i,

                "pred_sched_ratio": pred_sched_ratio_i,
                "true_sched_ratio": true_sched_ratio_i,
                "schedule_match": float(schedule_match),

                "admission_precision": admission_precision,
                "admission_recall": admission_recall,
                "admission_jaccard": admission_jaccard,

                "power_mae_all": power_mae_all_i,
                "power_rmse_all": power_rmse_all_i,
                "power_mae_sched": power_mae_sched_i,
                "power_rmse_sched": power_rmse_sched_i,

                "sr_power_mode": args.sr_power_mode,
            })

            if (i + 1) % int(args.print_every) == 0:
                print(
                    f"[{i+1}/{Ns}] "
                    f"pri_loss={np.nanmean(priority_losses):.6f} | "
                    f"corr={np.nanmean(priority_corr_list):.4f} | "
                    f"pred_sched={np.nanmean(pred_sched_ratios):.4f} | "
                    f"true_sched={np.nanmean(true_sched_ratios):.4f} | "
                    f"gnn_sr={np.nanmean(gnn_sr_list):.3f} | "
                    f"teacher_sr={np.nanmean(teacher_sr_list):.3f}"
                )

    teacher_sr_mean = float(np.nanmean(teacher_sr_list))
    gnn_sr_mean = float(np.nanmean(gnn_sr_list))

    if np.isfinite(gnn_sr_mean) and teacher_sr_mean > 0:
        sr_ratio = gnn_sr_mean / teacher_sr_mean
    else:
        sr_ratio = float("nan")

    result = {
        "dataset": args.dataset_name,
        "model_name": args.model_name,
        "model_type": args.model_type,
        "split_mode": args.split_mode,
        "test_data": args.test_data,
        "model_path": args.model_path,
        "n_samples": int(Ns),

        "priority_loss": float(np.nanmean(priority_losses)),
        "priority_mse": float(np.nanmean(priority_mse_list)),
        "priority_mae": float(np.nanmean(priority_mae_list)),
        "priority_corr": float(np.nanmean(priority_corr_list)),

        "pred_sched_ratio": float(np.nanmean(pred_sched_ratios)),
        "true_sched_ratio": float(np.nanmean(true_sched_ratios)),
        "schedule_match": float(np.nanmean(schedule_match_list)),

        "admission_precision": float(np.nanmean(admission_precision_list)),
        "admission_recall": float(np.nanmean(admission_recall_list)),
        "admission_jaccard": float(np.nanmean(admission_jaccard_list)),

        "power_mae_all": float(np.nanmean(power_mae_all_list)) if power_mae_all_list else float("nan"),
        "power_rmse_all": float(np.nanmean(power_rmse_all_list)) if power_rmse_all_list else float("nan"),
        "power_mae_sched": float(np.nanmean(power_mae_sched_list)) if power_mae_sched_list else float("nan"),
        "power_rmse_sched": float(np.nanmean(power_rmse_sched_list)) if power_rmse_sched_list else float("nan"),

        "teacher_sr_mean": teacher_sr_mean,
        "teacher_sr_std": float(np.nanstd(teacher_sr_list)),
        "gnn_sr_mean": gnn_sr_mean,
        "gnn_sr_std": float(np.nanstd(gnn_sr_list)),
        "sr_ratio": sr_ratio,
        "sr_power_mode": args.sr_power_mode,
    }

    print("\n========== Evaluation Result ==========")
    for k, v in result.items():
        print(f"{k}: {v}")

    if args.out_csv:
        out_dir = os.path.dirname(args.out_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        file_exists = os.path.exists(args.out_csv)

        with open(args.out_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result.keys()))

            if not file_exists:
                writer.writeheader()

            writer.writerow(result)

        print(f"\n>>> Appended result to: {args.out_csv}")

    if args.out_detail_csv:
        out_dir = os.path.dirname(args.out_detail_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        if len(detail_rows) == 0:
            print(f"[WARN] No per-sample detail rows to save: {args.out_detail_csv}")
        else:
            with open(args.out_detail_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
                writer.writeheader()
                writer.writerows(detail_rows)

            print(f">>> Saved per-sample detail CSV to: {args.out_detail_csv}")

    return result


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model_type", type=str, required=True, choices=["priority", "priority_power"])
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--test_data", type=str, required=True)
    ap.add_argument("--stats_from", type=str, required=True)
    ap.add_argument("--out_csv", type=str, default="./cf_data/results/eval_results.csv")

    ap.add_argument(
        "--out_detail_csv",
        type=str,
        default=None,
        help="Optional per-sample CSV for Sum-rate CDF. Contains teacher_sr and gnn_sr.",
    )

    ap.add_argument("--dataset_name", type=str, default="static")
    ap.add_argument("--model_name", type=str, default="model")
    ap.add_argument("--split_mode", type=str, default="iid")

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

    ap.add_argument(
        "--sr_power_mode",
        type=str,
        default="wmmse",
        help=(
            "priority model: teacher|half|wmmse. "
            "priority_power model: pred|teacher|wmmse."
        ),
    )

    ap.add_argument("--skip_sr", action="store_true")
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--print_every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])

    args = ap.parse_args()

    evaluate(args)


if __name__ == "__main__":
    main()