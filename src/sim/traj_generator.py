import os
import gc
import numpy as np
from tqdm import tqdm

from src.sim.sim_config import SimConfig
from src.core.utils import set_seed, assert_feasible
from src.sim.wireless_network import CellFreeNetwork


def compute_beta_db_stats(beta_stack: np.ndarray) -> tuple[float, float]:
    """
    beta_stack: [N, T, A, U] linear
    """
    beta_db = 10.0 * np.log10(beta_stack + 1e-12)
    mu = float(beta_db.mean())
    sigma = float(beta_db.std() + 1e-6)
    return mu, sigma


def build_adj_topL(beta_AU: np.ndarray, topL: int) -> np.ndarray:
    """
    每個 UE 只連 TopL 個最強 AP
    beta_AU: [A,U]
    return adj: [A,U] in {0,1} float32
    """
    A, U = beta_AU.shape
    topL = max(1, min(int(topL), A))
    adj = np.zeros((A, U), dtype=np.float32)
    for u in range(U):
        idx = np.argsort(-beta_AU[:, u])[:topL]
        adj[idx, u] = 1.0
    return adj


def build_adj_percentile_min1(beta_AU: np.ndarray, keep_percent: float) -> np.ndarray:
    """
    Percentile adjacency + 保險：每個 UE 至少有 1 條邊（Top-1）
    """
    A, U = beta_AU.shape

    keep_percent = float(keep_percent)
    keep_percent = max(0.1, min(keep_percent, 100.0))

    thr = np.percentile(beta_AU, 100.0 - keep_percent)
    adj = (beta_AU >= thr).astype(np.float32)

    col_sum = adj.sum(axis=0)
    isolated = np.where(col_sum == 0.0)[0]
    if isolated.size > 0:
        for u in isolated:
            a_best = int(np.argmax(beta_AU[:, int(u)]))
            adj[a_best, int(u)] = 1.0

    return adj


def _ensure_dir(path: str):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def generate_trajectory_chunks(
    out_prefix: str,
    drops: int,
    time_steps: int,
    cfg: SimConfig,
    ofdm: str = "full",
    adj_mode: str = "topL",
    topL: int = 8,
    keep_percent: float = 10.0,
    chunk: int = 10,
    store_hhat_only: bool = False,
    norm_params: tuple[float, float] | None = None,
    compute_stats_on_train: bool = True,
):
    """
    Generate trajectory dataset in chunks to avoid RAM blow-up.
    """
    assert_feasible(cfg)
    set_seed(cfg.seed)

    if ofdm not in ("full", "center"):
        raise ValueError("--ofdm must be 'full' or 'center'")
    if adj_mode not in ("topL", "percentile"):
        raise ValueError("--adj_mode must be 'topL' or 'percentile'")

    _ensure_dir(out_prefix)

    if norm_params is None and compute_stats_on_train:
        print(">>> [Pass1] Computing beta dB stats on TRAIN (beta only, no storing H)...")
        net1 = CellFreeNetwork(cfg)
        beta_collect = []
        for _ in tqdm(range(drops), desc="Pass1 scenes"):
            seq_beta = []
            for _t in range(time_steps):
                _ue_pos, _ap_pos, beta, _pilot_id, _H, _Hhat = net1.generate_drop(pilot_method="greedy")
                seq_beta.append(beta.astype(np.float32))
            beta_collect.append(np.stack(seq_beta, axis=0))

        beta_stack = np.stack(beta_collect, axis=0)
        mu, sigma = compute_beta_db_stats(beta_stack)
        print(f">>> [Pass1] beta_db stats: mu={mu:.3f}, sigma={sigma:.3f}")
        del beta_collect, beta_stack, net1
        gc.collect()
    else:
        if norm_params is None:
            mu, sigma = 0.0, 1.0
            print(">>> [Warn] norm_params not provided; using mu=0,sigma=1.")
        else:
            mu, sigma = float(norm_params[0]), float(norm_params[1])
            print(f">>> Using provided norm_params: mu={mu:.3f}, sigma={sigma:.3f}")

    print(f">>> [Pass2] Writing chunks: drops={drops}, T={time_steps}, chunk={chunk}, ofdm={ofdm}, store_hhat_only={store_hhat_only}")
    net = CellFreeNetwork(cfg)

    part_idx = 0
    written = 0
    pbar = tqdm(total=drops, desc="Pass2 scenes")

    while written < drops:
        n_this = min(chunk, drops - written)

        betas = []
        pilots = []
        ue_pos_all = []
        ap_pos_all = []
        adj_all = []

        H_all = []
        Hhat_all = []

        for _n in range(n_this):
            seq_beta = []
            seq_pilot = []
            seq_ue_pos = []
            seq_adj = []
            seq_H = []
            seq_Hhat = []

            ap_pos_scene = None

            for _t in range(time_steps):
                ue_pos, ap_pos, beta, pilot_id, H, Hhat = net.generate_drop(pilot_method="greedy")
                if ap_pos_scene is None:
                    ap_pos_scene = ap_pos.astype(np.float32)

                if adj_mode == "topL":
                    adj = build_adj_topL(beta, topL=topL)
                else:
                    adj = build_adj_percentile_min1(beta, keep_percent=keep_percent)

                seq_beta.append(beta.astype(np.float32))
                seq_pilot.append(pilot_id.astype(np.int32))
                seq_ue_pos.append(ue_pos.astype(np.float32))
                seq_adj.append(adj.astype(np.float32))

                if ofdm == "full":
                    H_ofdm = H.astype(np.complex64)
                    Hhat_ofdm = Hhat.astype(np.complex64)
                    if not store_hhat_only:
                        seq_H.append(H_ofdm)
                    seq_Hhat.append(Hhat_ofdm)
                else:
                    F = H.shape[-1]
                    cf = F // 2
                    H_nb = H[:, :, :, cf].astype(np.complex64)
                    Hhat_nb = Hhat[:, :, :, cf].astype(np.complex64)
                    if not store_hhat_only:
                        seq_H.append(H_nb)
                    seq_Hhat.append(Hhat_nb)

            betas.append(np.stack(seq_beta, axis=0))
            pilots.append(np.stack(seq_pilot, axis=0))
            ue_pos_all.append(np.stack(seq_ue_pos, axis=0))
            adj_all.append(np.stack(seq_adj, axis=0))
            ap_pos_all.append(ap_pos_scene)

            if not store_hhat_only:
                H_all.append(np.stack(seq_H, axis=0))
            Hhat_all.append(np.stack(seq_Hhat, axis=0))

            written += 1
            pbar.update(1)

        beta_chunk = np.stack(betas, axis=0)
        pilot_chunk = np.stack(pilots, axis=0)
        ue_pos_chunk = np.stack(ue_pos_all, axis=0)
        ap_pos_chunk = np.stack(ap_pos_all, axis=0)
        adj_chunk = np.stack(adj_all, axis=0)
        Hhat_chunk = np.stack(Hhat_all, axis=0)
        H_chunk = None
        if not store_hhat_only:
            H_chunk = np.stack(H_all, axis=0)

        out_path = f"{out_prefix}.part{part_idx:03d}.npz"
        npz_kwargs = dict(
            beta=beta_chunk,
            pilot=pilot_chunk,
            ue_pos=ue_pos_chunk,
            ap_pos=ap_pos_chunk,
            adj=adj_chunk,
            Hhat=Hhat_chunk,
            beta_mu_db=np.float32(mu),
            beta_sigma_db=np.float32(sigma),
        )
        if not store_hhat_only:
            npz_kwargs["H"] = H_chunk

        np.savez_compressed(out_path, **npz_kwargs)
        print(f"\n>>> Saved chunk: {out_path} | scenes={n_this} | Hhat shape={Hhat_chunk.shape}")

        del betas, pilots, ue_pos_all, ap_pos_all, adj_all, H_all, Hhat_all
        del beta_chunk, pilot_chunk, ue_pos_chunk, ap_pos_chunk, adj_chunk, Hhat_chunk, H_chunk
        gc.collect()

        part_idx += 1

    pbar.close()
    print(f">>> Done. Wrote {part_idx} chunk files with prefix: {out_prefix}")
    return mu, sigma