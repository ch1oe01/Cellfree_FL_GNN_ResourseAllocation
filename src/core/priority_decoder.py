import numpy as np


def build_proxy_kappa(beta: np.ndarray, A_mat: np.ndarray) -> np.ndarray:
    """
    Same proxy as baseline-1 style:
      kappa[u,v] = sum_{a in cluster(u)} beta[a,v]
    """
    return (A_mat @ beta).astype(np.float32)  # [U,U]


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
    score =
        priority_weight * sum(priority of scheduled users)
        - interf_weight * sum(intra-RB pairwise proxy interference)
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
    Original greedy decoder.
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
    Greedy local repair:
      1) insert high-priority unscheduled UE into available RB
      2) move scheduled UE to another RB
      3) swap unscheduled high-priority UE with lower-priority scheduled UE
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

    for _ in range(max_passes):
        improved = False

        scheduled = np.where(S.sum(axis=1) > 0)[0]
        unscheduled = np.where(S.sum(axis=1) == 0)[0]
        unscheduled = unscheduled[np.argsort(-priority[unscheduled])]
        unscheduled = unscheduled[:top_unscheduled]

        # ----------------------
        # 1) insert
        # ----------------------
        for u in unscheduled:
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

        # ----------------------
        # 2) move
        # ----------------------
        scheduled = np.where(S.sum(axis=1) > 0)[0]
        for u in scheduled:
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

        # ----------------------
        # 3) swap
        # ----------------------
        scheduled = np.where(S.sum(axis=1) > 0)[0]
        unscheduled = np.where(S.sum(axis=1) == 0)[0]
        unscheduled = unscheduled[np.argsort(-priority[unscheduled])]
        unscheduled = unscheduled[:top_unscheduled]

        for u_in in unscheduled:
            for u_out in scheduled:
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
        "final_score": float(best_score),
        "sched_ratio": float((S.sum(axis=1) > 0).mean()),
        "idle_ratio": float((S.sum(axis=1) == 0).mean()),
        "rb_load": S.sum(axis=0).copy(),
    }
    return S, dbg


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