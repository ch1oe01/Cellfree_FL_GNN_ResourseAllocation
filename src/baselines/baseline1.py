# baseline1
import numpy as np

from src.sim.sim_config import SimConfig
from src.phy.common import (
    local_lmmse_combining,
    effective_coupling,
    wmmse_power,
    sum_rate,
)


def init_topL_clustering(beta: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """
    Top-L user-centric clustering with per-AP load repair.

    Input:
      beta: [A,U]
    Return:
      A_mat: [U,A] in {0,1}
    """
    A, U = cfg.n_ap, cfg.n_ue
    A_mat = np.zeros((U, A), dtype=np.int32)

    for u in range(U):
        idx = np.argsort(-beta[:, u])[: cfg.TopL]
        A_mat[u, idx] = 1

    # AP load repair
    load = A_mat.sum(axis=0)
    for a in range(A):
        while load[a] > cfg.Ca:
            us = np.where(A_mat[:, a] == 1)[0]
            u_drop = us[np.argmin(beta[a, us])]
            A_mat[u_drop, a] = 0
            load[a] -= 1

    # ensure each UE has at least one AP
    for u in range(U):
        if A_mat[u].sum() == 0:
            a_best = int(np.argmax(beta[:, u]))
            A_mat[u, a_best] = 1

    return A_mat


def rb_matching_capacity(
    beta: np.ndarray,
    pilot_id: np.ndarray,
    A_mat: np.ndarray,
    p: np.ndarray,
    cfg: SimConfig,
    rng: np.random.Generator,
):
    """
    Greedy packing into K RBs with per-RB capacity Q.
    If K*Q < U, only up to K*Q UEs are scheduled.

    Input:
      beta    : [A,U]
      pilot_id: [U]
      A_mat   : [U,A]
      p       : [U] (currently unused but kept for interface consistency)
    Return:
      S       : [U,K] in {0,1}
    """
    U, K, Q = cfg.n_ue, cfg.K, cfg.Q

    # proxy coupling: kappa[u,v] = sum_{a in A_u} beta[a,v]
    kappa = (A_mat @ beta).astype(np.float32)  # [U,U]

    groups = [[] for _ in range(K)]
    load = np.zeros((K,), dtype=np.int32)

    order = np.arange(U)
    rng.shuffle(order)

    max_sched = min(U, K * Q)
    sched_users = order[:max_sched]

    def incr_cost(u, k):
        c = 0.0
        for v in groups[k]:
            base = float(kappa[u, v] + kappa[v, u])
            pc = cfg.lambda_pc * base if pilot_id[u] == pilot_id[v] else 0.0
            c += cfg.lambda_I * base + pc
        return c

    for u in sched_users:
        u = int(u)
        best_k = None
        best_val = 1e30

        for k in range(K):
            if load[k] >= Q:
                continue
            val = incr_cost(u, k)
            if val < best_val:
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


def run_baseline1_simple(
    beta: np.ndarray,
    pilot_id: np.ndarray,
    H: np.ndarray,
    Hhat: np.ndarray,
    cfg: SimConfig,
    rng: np.random.Generator,
):
    """
    Baseline-1:
      TopL clustering + Greedy RB matching + WMMSE power

    Inputs:
      beta    : [A,U]
      pilot_id: [U]
      H       : [A,U,M]
      Hhat    : [A,U,M]
    Returns:
      A_mat, S, p, C, n_eff, sr
    """
    A_mat = init_topL_clustering(beta, cfg)
    p = np.full((cfg.n_ue,), 0.5 * float(cfg.pmax), dtype=np.float32)

    S = rb_matching_capacity(beta, pilot_id, A_mat, p, cfg, rng=rng)

    V = local_lmmse_combining(Hhat, A_mat, S, p, cfg)
    C, n_eff = effective_coupling(H, V, A_mat, cfg)
    p = wmmse_power(C, n_eff, S, p, cfg, iters=cfg.wmmse_iters)

    # recompute with updated power
    V = local_lmmse_combining(Hhat, A_mat, S, p, cfg)
    C, n_eff = effective_coupling(H, V, A_mat, cfg)
    sr = sum_rate(C, n_eff, S, p, cfg)

    return (
        A_mat.astype(np.int32),
        S.astype(np.int32),
        p.astype(np.float32),
        C.astype(np.complex64),
        n_eff.astype(np.float32),
        float(sr),
    )