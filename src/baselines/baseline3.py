import numpy as np

from src.sim.sim_config import SimConfig
from src.baselines.baseline1 import init_topL_clustering, rb_matching_capacity
from src.phy.common import (
    local_lmmse_combining,
    effective_coupling,
    wmmse_power,
    sum_rate,
)


def clustering_swap_improve(
    beta: np.ndarray,
    A_mat: np.ndarray,
    cfg: SimConfig,
    rng: np.random.Generator,
):
    """
    Random local search improvement for clustering.
    """
    A, U = cfg.n_ap, cfg.n_ue
    load = A_mat.sum(axis=0).astype(np.int32)
    beta_sum_ap = np.sum(beta, axis=1)  # [A]

    for _ in range(cfg.swap_trials_per_iter):
        u = int(rng.integers(0, U))
        served_aps = np.where(A_mat[u] == 1)[0]
        if len(served_aps) == 0:
            continue

        a_old = int(served_aps[rng.integers(0, len(served_aps))])

        cand = np.argsort(-beta[:, u])[: min(A, cfg.TopL * 3)]
        cand = [int(a) for a in cand if A_mat[u, a] == 0]
        if len(cand) == 0:
            continue

        a_new = int(cand[rng.integers(0, len(cand))])

        if load[a_new] >= cfg.Ca:
            continue

        util_old = float(beta[a_old, u] - cfg.lambda_I * (beta_sum_ap[a_old] - beta[a_old, u]))
        util_new = float(beta[a_new, u] - cfg.lambda_I * (beta_sum_ap[a_new] - beta[a_new, u]))

        if util_new > util_old:
            A_mat[u, a_old] = 0
            load[a_old] -= 1
            A_mat[u, a_new] = 1
            load[a_new] += 1

    return A_mat


def teacher_ao(
    beta: np.ndarray,
    pilot_id: np.ndarray,
    H: np.ndarray,
    Hhat: np.ndarray,
    cfg: SimConfig,
    rng: np.random.Generator,
):
    """
    Baseline-3 / strong heuristic:
      AO loop with best-so-far selection.

    Returns best (A_mat, S, p, C, n_eff, sr) across AO iterations.
    """

    def eval_current(A_mat_, S_, p_):
        V_ = local_lmmse_combining(Hhat, A_mat_, S_, p_, cfg)
        C_, n_eff_ = effective_coupling(H, V_, A_mat_, cfg)
        sr_ = sum_rate(C_, n_eff_, S_, p_, cfg)
        return C_, n_eff_, float(sr_)

    # init
    A_mat = init_topL_clustering(beta, cfg)
    p = np.full((cfg.n_ue,), 0.5 * cfg.pmax, dtype=np.float32)
    S = rb_matching_capacity(beta, pilot_id, A_mat, p, cfg, rng=rng)

    C, n_eff, sr = eval_current(A_mat, S, p)

    best_sr = sr
    best_A = A_mat.copy()
    best_S = S.copy()
    best_p = p.copy()
    best_C = C.copy()
    best_n = n_eff.copy()

    # AO loop
    for _ in range(cfg.ao_iters):
        # 1) clustering local improvement
        A_mat = clustering_swap_improve(beta, A_mat, cfg, rng)

        # 2) RB scheduling
        S = rb_matching_capacity(beta, pilot_id, A_mat, p, cfg, rng=rng)

        # 3) combining/coupling + WMMSE power
        V = local_lmmse_combining(Hhat, A_mat, S, p, cfg)
        C, n_eff = effective_coupling(H, V, A_mat, cfg)
        p = wmmse_power(C, n_eff, S, p, cfg, iters=cfg.wmmse_iters)

        # 4) evaluate
        C_eval, n_eval, sr_eval = eval_current(A_mat, S, p)

        # 5) keep best-so-far
        if sr_eval > best_sr:
            best_sr = sr_eval
            best_A = A_mat.copy()
            best_S = S.copy()
            best_p = p.copy()
            best_C = C_eval.copy()
            best_n = n_eval.copy()

    return (
        best_A.astype(np.int32),
        best_S.astype(np.int32),
        best_p.astype(np.float32),
        best_C.astype(np.complex64),
        best_n.astype(np.float32),
        float(best_sr),
    )


def run_baseline3_ao(
    beta: np.ndarray,
    pilot_id: np.ndarray,
    H: np.ndarray,
    Hhat: np.ndarray,
    cfg: SimConfig,
    rng: np.random.Generator,
):
    """
    Wrapper for Baseline-3 AO.
    """
    return teacher_ao(beta, pilot_id, H, Hhat, cfg, rng)