import math
import numpy as np

from src.sim.sim_config import SimConfig
from src.core.utils import prelog


def groups_from_S(S: np.ndarray, cfg: SimConfig):
    """
    把 hard schedule matrix S[U,K] 轉成每個 RB 的 UE group list。

    Args:
        S: [U,K], S[u,k]=1 代表 UE u 被排到 RB k
        cfg: SimConfig

    Returns:
        list of length K，每個元素是該 RB 上的 UE index list
    """
    return [np.where(S[:, k] == 1)[0].tolist() for k in range(cfg.K)]


def local_lmmse_combining(
    Hhat: np.ndarray,
    A_mat: np.ndarray,
    S: np.ndarray,
    p: np.ndarray,
    cfg: SimConfig,
):
    """
    計算每個 AP 對每個 UE 的 local LMMSE combining vector。

    Args:
        Hhat : [A,U,M] complex
        A_mat: [U,A] in {0,1}
        S    : [U,K] in {0,1}
        p    : [U] power
        cfg  : SimConfig

    Returns:
        V    : [A,U,M] complex combining vectors
    """
    A, U, M = cfg.n_ap, cfg.n_ue, cfg.M
    sigma2 = cfg.noise_power_lin

    V = np.zeros((A, U, M), dtype=np.complex64)
    I = np.eye(M, dtype=np.complex64)

    groups = groups_from_S(S, cfg)

    for users in groups:
        if len(users) == 0:
            continue

        users = [int(u) for u in users]

        for a in range(A):
            R = (sigma2 * I).copy()

            for v in users:
                hv = Hhat[a, v, :].reshape(M, 1)
                R += (p[v] * (hv @ hv.conj().T)).astype(np.complex64)

            for u in users:
                if A_mat[u, a] == 0:
                    continue

                hu = Hhat[a, u, :].reshape(M, 1)
                V[a, u, :] = np.linalg.solve(R, hu).reshape(M,).astype(np.complex64)

    return V


def effective_coupling(
    H: np.ndarray,
    V: np.ndarray,
    A_mat: np.ndarray,
    cfg: SimConfig,
):
    """
    把真實通道 H 與 combining vector V 轉成等效耦合矩陣。

    Args:
        H    : [A,U,M] complex
        V    : [A,U,M] complex
        A_mat: [U,A]
        cfg  : SimConfig

    Returns:
        C    : [U,U] complex
               C[u,v] 表示 UE v 對 UE u 的等效通道影響
        n_eff: [U] float
               每個 UE 的 effective noise
    """
    U = cfg.n_ue
    sigma2 = cfg.noise_power_lin

    C = np.zeros((U, U), dtype=np.complex64)
    n_eff = np.zeros((U,), dtype=np.float32)

    for u in range(U):
        aps = np.where(A_mat[u] == 1)[0]

        if len(aps) == 0:
            continue

        for a in aps:
            vu = V[a, u, :]

            n_eff[u] += float(sigma2 * np.vdot(vu, vu).real)

            C[u, :] += np.array(
                [np.vdot(vu, H[a, v, :]) for v in range(U)],
                dtype=np.complex64,
            )

    return C, n_eff


def wmmse_power(
    C: np.ndarray,
    n_eff: np.ndarray,
    S: np.ndarray,
    p_init: np.ndarray,
    cfg: SimConfig,
    iters: int,
):
    """
    Per-RB WMMSE power update under hard grouping S。

    Args:
        C     : [U,U] complex effective coupling matrix
        n_eff : [U] effective noise
        S     : [U,K] hard schedule matrix
        p_init: [U] initial power
        cfg   : SimConfig
        iters : WMMSE iteration number

    Returns:
        p     : [U] updated power
    """
    p = p_init.copy().astype(np.float32)
    vtx = np.sqrt(np.maximum(p, 0.0)).astype(np.float32)

    groups = groups_from_S(S, cfg)

    for _ in range(iters):
        for users in groups:
            if len(users) == 0:
                continue

            users = [int(u) for u in users]

            u_rx = np.zeros((len(users),), dtype=np.complex64)
            den = np.zeros((len(users),), dtype=np.float32)

            for ii, i in enumerate(users):
                d = float(n_eff[i])

                for j in users:
                    d += float((vtx[j] ** 2) * (np.abs(C[i, j]) ** 2))

                den[ii] = d
                u_rx[ii] = (C[i, i] * vtx[i]) / (d + 1e-12)

            w = np.zeros((len(users),), dtype=np.float32)

            for ii, i in enumerate(users):
                term = float((u_rx[ii].conjugate() * C[i, i] * vtx[i]).real)
                e = 1.0 - 2.0 * term + (np.abs(u_rx[ii]) ** 2) * den[ii]
                e = max(float(e), 1e-6)
                w[ii] = 1.0 / e

            for ii, i in enumerate(users):
                num = float(w[ii] * (u_rx[ii].conjugate() * C[i, i]).real)

                d = 1e-12
                for kk, k in enumerate(users):
                    d += float(
                        w[kk]
                        * (np.abs(u_rx[kk]) ** 2)
                        * (np.abs(C[k, i]) ** 2)
                    )

                v_new = max(0.0, num / d)
                v_new = min(v_new, math.sqrt(cfg.pmax))

                vtx[i] = v_new
                p[i] = float(min(cfg.pmax, max(0.0, v_new * v_new)))

    return p


def sum_rate(
    C: np.ndarray,
    n_eff: np.ndarray,
    S: np.ndarray,
    p: np.ndarray,
    cfg: SimConfig,
):
    """
    Compute system sum-rate under hard grouping S。

    Args:
        C    : [U,U] effective coupling
        n_eff: [U] effective noise
        S    : [U,K] hard schedule matrix
        p    : [U] transmit power
        cfg  : SimConfig

    Returns:
        sum-rate with prelog factor
    """
    U = cfg.n_ue
    total = 0.0
    pl = prelog(cfg)

    groups = groups_from_S(S, cfg)

    for u in range(U):
        if S[u].sum() == 0:
            continue

        k = int(np.argmax(S[u]))
        users = groups[k]

        sig = p[u] * (np.abs(C[u, u]) ** 2)

        interf = 0.0
        for v in users:
            if v == u:
                continue
            interf += p[v] * (np.abs(C[u, v]) ** 2)

        sinr = float(sig / (interf + float(n_eff[u]) + 1e-12))
        total += math.log2(1.0 + sinr)

    return pl * float(total)