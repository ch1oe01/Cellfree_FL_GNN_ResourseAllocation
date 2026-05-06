import numpy as np
import networkx as nx

from src.sim.sim_config import SimConfig
from src.phy.common import (
    local_lmmse_combining,
    effective_coupling,
    sum_rate,
)


def _ensure_beta_shape(beta: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """
    Ensure beta shape is [A,U].
    """
    A, U = cfg.n_ap, cfg.n_ue
    if beta.shape == (A, U):
        return beta
    if beta.shape == (U, A):
        return beta.T
    raise ValueError(f"beta shape {beta.shape} not compatible with (A,U)=({A},{U})")


def user_centric_threshold_clustering(
    beta: np.ndarray,
    cfg: SimConfig,
    thr_db: float = 10.0,
    topL: int | None = None,
    Ca: int | None = None,
) -> np.ndarray:
    """
    Baseline-2 clustering:
      UE u selects APs with beta_db >= max_db - thr_db,
      then caps to TopL,
      then greedy per-AP load cap Ca.

    Return:
      A_mat [U,A]
    """
    beta = _ensure_beta_shape(beta, cfg)
    A, U = cfg.n_ap, cfg.n_ue

    topL = int(cfg.TopL if topL is None else topL)
    Ca = int(cfg.Ca if Ca is None else Ca)
    topL = max(1, min(topL, A))
    Ca = max(1, Ca)

    beta_db = 10.0 * np.log10(beta + 1e-12)

    cand_lists = []
    for u in range(U):
        m = float(beta_db[:, u].max())
        cand = np.where(beta_db[:, u] >= (m - thr_db))[0]
        cand = cand[np.argsort(-beta[cand, u])]
        cand = cand[:topL]

        if cand.size == 0:
            cand = np.array([int(np.argmax(beta[:, u]))], dtype=int)

        cand_lists.append(cand.tolist())

    A_mat = np.zeros((U, A), dtype=np.int32)
    ap_load = np.zeros((A,), dtype=np.int32)

    # Pass 1: ensure each UE has at least one AP
    ue_order = np.argsort(-beta.sum(axis=0))  # strong UE first
    for u in ue_order:
        chosen = None
        for a in cand_lists[int(u)]:
            if ap_load[a] < Ca:
                chosen = a
                break

        if chosen is None:
            chosen = min(cand_lists[int(u)], key=lambda aa: ap_load[aa])

        A_mat[int(u), int(chosen)] = 1
        ap_load[int(chosen)] += 1

    # Pass 2: add more APs up to topL if capacity allows
    for u in ue_order:
        current = int(A_mat[int(u)].sum())
        if current >= topL:
            continue

        for a in cand_lists[int(u)]:
            if A_mat[int(u), int(a)] == 1:
                continue
            if ap_load[int(a)] < Ca:
                A_mat[int(u), int(a)] = 1
                ap_load[int(a)] += 1
                current += 1
                if current >= topL:
                    break

    return A_mat


def build_kappa(beta: np.ndarray, A_mat: np.ndarray, cfg: SimConfig, eps=1e-12) -> np.ndarray:
    """
    UE-UE coupling proxy:
      W[a,u] = beta[a,u] if AP a serves u else 0
      kappa = W^T W
    """
    beta = _ensure_beta_shape(beta, cfg)
    W = beta * (A_mat.T.astype(beta.dtype))  # [A,U]
    kappa = W.T @ W
    np.fill_diagonal(kappa, 0.0)

    scale = np.percentile(kappa, 90) + eps
    return (kappa / scale).astype(np.float32)


def graph_coloring_schedule(
    beta: np.ndarray,
    A_mat: np.ndarray,
    cfg: SimConfig,
    topM: int = 6,
    allow_conflicts: bool = True,
    rng=None,
) -> np.ndarray:
    """
    Schedule by graph coloring + min-conflict RB assignment.
    Returns:
      S [U,K]
    """
    rng = np.random.default_rng(1234) if rng is None else rng
    U, K, Q = cfg.n_ue, cfg.K, cfg.Q

    kappa = build_kappa(beta, A_mat, cfg)

    G = nx.Graph()
    G.add_nodes_from(range(U))

    M = max(1, int(topM))
    for u in range(U):
        cand = np.argsort(-kappa[u, :])
        cnt = 0
        for v in cand:
            if v == u:
                continue
            if kappa[u, v] <= 0:
                break
            G.add_edge(int(u), int(v), weight=float(kappa[u, v]))
            cnt += 1
            if cnt >= M:
                break

    coloring = nx.coloring.greedy_color(G, strategy="largest_first")
    for u in range(U):
        if u not in coloring:
            coloring[u] = 0

    color_to_users = {}
    for u, c in coloring.items():
        color_to_users.setdefault(int(c), []).append(int(u))

    colors = sorted(color_to_users.keys())
    num_colors = len(colors)

    S = np.zeros((U, K), dtype=np.int32)

    if num_colors <= K:
        for rb, c in enumerate(colors):
            users = color_to_users[c]
            if len(users) > Q:
                users = rng.choice(users, size=Q, replace=False).tolist()
            for u in users:
                S[u, rb] = 1
        return S

    if not allow_conflicts:
        for rb, c in enumerate(colors[:K]):
            users = color_to_users[c]
            if len(users) > Q:
                users = rng.choice(users, size=Q, replace=False).tolist()
            for u in users:
                S[u, rb] = 1
        return S

    # min-conflict assignment to K RBs
    groups = [(c, color_to_users[c]) for c in colors]
    groups.sort(key=lambda x: len(x[1]), reverse=True)

    rb_users = [[] for _ in range(K)]

    for _c, users in groups:
        if len(users) > Q:
            users = rng.choice(users, size=Q, replace=False).tolist()

        best_rb, best_cost = 0, None
        for rb in range(K):
            if len(rb_users[rb]) == 0:
                cost = 0.0
            else:
                vs = np.array(rb_users[rb], dtype=int)
                cost = float(np.sum(kappa[np.ix_(users, vs)]))

            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_rb = rb

        rb_users[best_rb].extend(users)

    for rb in range(K):
        for u in rb_users[rb][:Q]:
            S[u, rb] = 1

    return S


def fractional_power_control(
    beta: np.ndarray,
    A_mat: np.ndarray,
    cfg: SimConfig,
    alpha: float = 0.6,
    eps=1e-12,
) -> np.ndarray:
    """
    Fractional power control:
      p_u = pmax * gamma_u^{-alpha}
      gamma_u = sum_{a in cluster(u)} beta[a,u]
    """
    beta = _ensure_beta_shape(beta, cfg)
    U = cfg.n_ue

    gamma = np.zeros((U,), dtype=np.float64)
    for u in range(U):
        ap_idx = np.where(A_mat[u] == 1)[0]
        if ap_idx.size == 0:
            gamma[u] = 0.0
        else:
            gamma[u] = float(np.sum(beta[ap_idx, u]))

    gamma = np.maximum(gamma, eps)
    p = float(cfg.pmax) * (gamma ** (-float(alpha)))
    p = np.clip(p, 0.0, float(cfg.pmax)).astype(np.float32)
    return p


def run_baseline2_graph(
    beta: np.ndarray,
    pilot_id: np.ndarray,
    H: np.ndarray,
    Hhat: np.ndarray,
    cfg: SimConfig,
    rng=None,
    thr_db: float = 10.0,
    topM: int = 6,
    fpc_alpha: float = 0.6,
):
    """
    Baseline-2:
      UCGC clustering + Graph coloring RB scheduling + FPC power

    Inputs:
      beta    : [A,U]
      pilot_id: [U] (currently unused, kept for interface consistency)
      H       : [A,U,M]
      Hhat    : [A,U,M]
    Returns:
      A_mat, S, p, C, n_eff, sr
    """
    rng = np.random.default_rng(1234) if rng is None else rng

    A_mat = user_centric_threshold_clustering(
        beta,
        cfg,
        thr_db=thr_db,
        topL=cfg.TopL,
        Ca=cfg.Ca,
    )
    S = graph_coloring_schedule(
        beta,
        A_mat,
        cfg,
        topM=topM,
        allow_conflicts=True,
        rng=rng,
    )
    p = fractional_power_control(beta, A_mat, cfg, alpha=fpc_alpha)

    # unscheduled UE -> zero power for PHY evaluation
    scheduled = (S.sum(axis=1) > 0)
    p_use = p.copy()
    p_use[~scheduled] = 0.0

    V = local_lmmse_combining(Hhat, A_mat, S, p_use, cfg)
    C, n_eff = effective_coupling(H, V, A_mat, cfg)
    sr = sum_rate(C, n_eff, S, p_use, cfg)

    return (
        A_mat.astype(np.int32),
        S.astype(np.int32),
        p.astype(np.float32),   # return original FPC output
        C.astype(np.complex64),
        n_eff.astype(np.float32),
        float(sr),
    )