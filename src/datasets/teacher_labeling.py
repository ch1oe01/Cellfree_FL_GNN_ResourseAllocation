# teacher_labeling.py
import os
import numpy as np
from tqdm import tqdm

from src.sim.sim_config import SimConfig
from src.baselines.baseline3 import teacher_ao
from src.baselines.baseline2 import run_baseline2_graph
from src.baselines.baseline1 import run_baseline1_simple


def _ensure_out_dir(out_npz: str):
    folder = os.path.dirname(out_npz)
    if folder:
        os.makedirs(folder, exist_ok=True)


def _flatten_samplewise(arr: np.ndarray, sample_tail_dims: int):
    """
    Flatten all leading dims into sample dimension, while keeping the last
    `sample_tail_dims` dims as one sample.

    Examples
    --------
    beta  [N, A, U]            tail=2 -> [N, A, U]
    beta  [N, T, A, U]         tail=2 -> [N*T, A, U]

    pilot [N, U]               tail=1 -> [N, U]
    pilot [N, T, U]            tail=1 -> [N*T, U]

    ue_pos [N, U, 3]           tail=2 -> [N, U, 3]
    ue_pos [N, T, U, 3]        tail=2 -> [N*T, U, 3]

    H [N, A, U, M]             tail=3 -> [N, A, U, M]
    H [N, T, A, U, M]          tail=3 -> [N*T, A, U, M]

    H [N, A, U, M, F]          tail=4 -> [N, A, U, M, F]
    H [N, T, A, U, M, F]       tail=4 -> [N*T, A, U, M, F]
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


def _restore_sample_shape(flat_arr: np.ndarray, ref_arr: np.ndarray, sample_tail_dims: int):
    """
    Restore flattened outputs to the original leading shape of ref_arr.

    Example
    -------
    ref beta shape [N, T, A, U]
    flat A_out shape [N*T, U, A]
    restore -> [N, T, U, A]
    """
    lead_shape = ref_arr.shape[:-sample_tail_dims]
    sample_shape = flat_arr.shape[1:]
    return flat_arr.reshape(lead_shape + sample_shape)


def _flatten_channel_array(
    arr: np.ndarray,
    name: str,
    A_dim: int,
    U_dim: int,
) -> np.ndarray:
    """
    Convert H / Hhat to flattened narrowband shape [Ns, A, U, M].

    Supported input shapes:
      Static narrowband : [N, A, U, M]
      Traj narrowband   : [N, T, A, U, M]
      Static OFDM full  : [N, A, U, M, F]
      Traj OFDM full    : [N, T, A, U, M, F]

    Output:
      [Ns, A, U, M]
    """
    if arr.ndim < 4:
        raise ValueError(f"Unsupported {name} shape: {arr.shape}")

    # Case 1: narrowband
    # [..., A, U, M]
    if arr.shape[-3] == A_dim and arr.shape[-2] == U_dim:
        flat = _flatten_samplewise(arr, 3)
        print(f"Flattened {name} as narrowband: {arr.shape} -> {flat.shape}")
        return flat.astype(np.complex64)

    # Case 2: full OFDM
    # [..., A, U, M, F]
    if arr.ndim >= 5 and arr.shape[-4] == A_dim and arr.shape[-3] == U_dim:
        flat = _flatten_samplewise(arr, 4)
        fc = flat.shape[-1] // 2
        print(
            f"Flattened {name} as OFDM full: {arr.shape} -> {flat.shape}, "
            f"then reducing to center subcarrier f={fc}"
        )
        flat = flat[..., fc]
        return flat.astype(np.complex64)

    raise ValueError(
        f"Unsupported {name} shape: {arr.shape}. "
        f"Expected [..., A, U, M] or [..., A, U, M, F], "
        f"where A={A_dim}, U={U_dim}."
    )


def _prepare_inputs(d):
    beta = d["beta"]
    pilot = d["pilot"]
    ue_pos = d["ue_pos"]
    ap_pos = d["ap_pos"]
    H = d["H"]
    Hhat = d["Hhat"]
    mu = d["beta_mu_db"]
    sigma = d["beta_sigma_db"]

    print(f"beta shape  = {beta.shape}")
    print(f"pilot shape = {pilot.shape}")
    print(f"ue_pos shape= {ue_pos.shape}")
    print(f"ap_pos shape= {ap_pos.shape}")
    print(f"H shape     = {H.shape}")
    print(f"Hhat shape  = {Hhat.shape}")

    # beta: [..., A, U]
    beta_f = _flatten_samplewise(beta, 2)

    # pilot: [..., U]
    pilot_f = _flatten_samplewise(pilot, 1)

    # ue_pos: [..., U, 3]
    ue_pos_f = _flatten_samplewise(ue_pos, 2)

    # A and U dimensions are inferred from beta
    A_dim = beta.shape[-2]
    U_dim = beta.shape[-1]

    # H / Hhat:
    # Supported:
    #   Static narrowband : [N, A, U, M]
    #   Traj narrowband   : [N, T, A, U, M]
    #   Static OFDM full  : [N, A, U, M, F]
    #   Traj OFDM full    : [N, T, A, U, M, F]
    #
    # Output:
    #   H_f, Hhat_f -> [Ns, A, U, M]
    H_f = _flatten_channel_array(H, "H", A_dim=A_dim, U_dim=U_dim)
    Hhat_f = _flatten_channel_array(Hhat, "Hhat", A_dim=A_dim, U_dim=U_dim)

    # ap_pos special handling
    #
    # Case A:
    #   beta [N,A,U], ap_pos [N,A,3]
    #   beta [T,A,U], ap_pos [T,A,3]
    #   beta [N,T,A,U], ap_pos [N,T,A,3]
    #
    # Case B:
    #   beta [N,T,A,U], ap_pos [N,A,3]
    #   -> broadcast ap_pos across T
    if beta.ndim == 4 and ap_pos.ndim == 3:
        # beta: [N,T,A,U], ap_pos: [N,A,3]
        N, T = beta.shape[0], beta.shape[1]

        if ap_pos.shape[0] != N:
            raise ValueError(
                f"ap_pos first dim mismatch for traj broadcast: "
                f"beta.shape={beta.shape}, ap_pos.shape={ap_pos.shape}"
            )

        ap_pos_expand = np.repeat(ap_pos[:, None, :, :], T, axis=1)
        ap_pos_f = _flatten_samplewise(ap_pos_expand, 2)

    else:
        ap_pos_f = _flatten_samplewise(ap_pos, 2)

    Ns = beta_f.shape[0]

    if not (
        beta_f.shape[0]
        == pilot_f.shape[0]
        == ue_pos_f.shape[0]
        == ap_pos_f.shape[0]
        == H_f.shape[0]
        == Hhat_f.shape[0]
    ):
        raise ValueError(
            "Flattened sample counts mismatch: "
            f"beta={beta_f.shape[0]}, pilot={pilot_f.shape[0]}, "
            f"ue_pos={ue_pos_f.shape[0]}, ap_pos={ap_pos_f.shape[0]}, "
            f"H={H_f.shape[0]}, Hhat={Hhat_f.shape[0]}"
        )

    print(f"Flattened beta  shape = {beta_f.shape}")
    print(f"Flattened pilot shape = {pilot_f.shape}")
    print(f"Flattened ue_pos shape= {ue_pos_f.shape}")
    print(f"Flattened ap_pos shape= {ap_pos_f.shape}")
    print(f"Flattened H     shape = {H_f.shape}")
    print(f"Flattened Hhat  shape = {Hhat_f.shape}")

    return {
        "beta": beta,
        "pilot": pilot,
        "ue_pos": ue_pos,
        "ap_pos": ap_pos,
        "H": H,
        "Hhat": Hhat,
        "mu": mu,
        "sigma": sigma,
        "beta_f": beta_f,
        "pilot_f": pilot_f,
        "ue_pos_f": ue_pos_f,
        "ap_pos_f": ap_pos_f,
        "H_f": H_f,
        "Hhat_f": Hhat_f,
        "Ns": Ns,
    }


def _save_labeled_npz(
    out_npz: str,
    original,
    A_flat: np.ndarray,
    S_flat: np.ndarray,
    p_flat: np.ndarray,
    sr_flat: np.ndarray,
):
    beta = original["beta"]
    pilot = original["pilot"]
    ue_pos = original["ue_pos"]
    ap_pos = original["ap_pos"]
    H = original["H"]
    Hhat = original["Hhat"]
    mu = original["mu"]
    sigma = original["sigma"]

    # restore to original leading sample shape
    A_out = _restore_sample_shape(A_flat, beta, sample_tail_dims=2)
    S_out = _restore_sample_shape(S_flat, beta, sample_tail_dims=2)
    p_out = _restore_sample_shape(p_flat, pilot, sample_tail_dims=1)
    sr_out = _restore_sample_shape(sr_flat[:, None], pilot, sample_tail_dims=1).squeeze(-1)

    np.savez_compressed(
        out_npz,
        beta=beta,
        pilot=pilot,
        ue_pos=ue_pos,
        ap_pos=ap_pos,
        H=H,
        Hhat=Hhat,
        A=A_out.astype(np.int32),
        S=S_out.astype(np.int32),
        p=p_out.astype(np.float32),
        sum_rate=sr_out.astype(np.float32),
        beta_mu_db=mu,
        beta_sigma_db=sigma,
    )

    print(f"Saved labeled dataset: {out_npz}")


def label_with_teacher_ao(base_npz: str, out_npz: str, cfg: SimConfig):
    _ensure_out_dir(out_npz)

    d = np.load(base_npz)
    original = _prepare_inputs(d)

    beta_f = original["beta_f"]
    pilot_f = original["pilot_f"]
    H_f = original["H_f"]
    Hhat_f = original["Hhat_f"]
    Ns = original["Ns"]

    teacher_rng = np.random.default_rng(int(cfg.seed))

    As, Ss, ps, srs = [], [], [], []

    for i in tqdm(range(Ns), desc="Labeling with teacher_ao"):
        drop_seed = int(teacher_rng.integers(1, 1_000_000_000))
        rng = np.random.default_rng(drop_seed)

        A_mat, S, p, _C, _n, sr = teacher_ao(
            beta_f[i],
            pilot_f[i],
            H_f[i],
            Hhat_f[i],
            cfg,
            rng=rng,
        )

        As.append(A_mat.astype(np.int32))
        Ss.append(S.astype(np.int32))
        ps.append(p.astype(np.float32))
        srs.append(float(sr))

    A_flat = np.stack(As, axis=0)
    S_flat = np.stack(Ss, axis=0)
    p_flat = np.stack(ps, axis=0)
    sr_flat = np.asarray(srs, dtype=np.float32)

    _save_labeled_npz(out_npz, original, A_flat, S_flat, p_flat, sr_flat)

    print(f"Teacher AO SR: {np.mean(srs):.3f} ± {np.std(srs):.3f}")


def label_with_teacher_ucgc(
    base_npz: str,
    out_npz: str,
    cfg: SimConfig,
    thr_db: float = 10.0,
    topM: int = 6,
    fpc_alpha: float = 0.6,
):
    _ensure_out_dir(out_npz)

    d = np.load(base_npz)
    original = _prepare_inputs(d)

    beta_f = original["beta_f"]
    pilot_f = original["pilot_f"]
    H_f = original["H_f"]
    Hhat_f = original["Hhat_f"]
    Ns = original["Ns"]

    teacher_rng = np.random.default_rng(int(cfg.seed))

    As, Ss, ps, srs = [], [], [], []

    for i in tqdm(range(Ns), desc="Labeling with baseline2_graph"):
        drop_seed = int(teacher_rng.integers(1, 1_000_000_000))
        rng = np.random.default_rng(drop_seed)

        A_mat, S, p, _C, _n, sr = run_baseline2_graph(
            beta_f[i],
            pilot_f[i],
            H_f[i],
            Hhat_f[i],
            cfg,
            rng=rng,
            thr_db=thr_db,
            topM=topM,
            fpc_alpha=fpc_alpha,
        )

        As.append(A_mat.astype(np.int32))
        Ss.append(S.astype(np.int32))
        ps.append(p.astype(np.float32))
        srs.append(float(sr))

    A_flat = np.stack(As, axis=0)
    S_flat = np.stack(Ss, axis=0)
    p_flat = np.stack(ps, axis=0)
    sr_flat = np.asarray(srs, dtype=np.float32)

    _save_labeled_npz(out_npz, original, A_flat, S_flat, p_flat, sr_flat)

    print(f"Baseline-2 UCGC+GC+FPC SR: {np.mean(srs):.3f} ± {np.std(srs):.3f}")


def label_with_teacher_b1(base_npz: str, out_npz: str, cfg: SimConfig):
    _ensure_out_dir(out_npz)

    d = np.load(base_npz)
    original = _prepare_inputs(d)

    beta_f = original["beta_f"]
    pilot_f = original["pilot_f"]
    H_f = original["H_f"]
    Hhat_f = original["Hhat_f"]
    Ns = original["Ns"]

    teacher_rng = np.random.default_rng(int(cfg.seed))

    As, Ss, ps, srs = [], [], [], []

    for i in tqdm(range(Ns), desc="Labeling with baseline1"):
        drop_seed = int(teacher_rng.integers(1, 1_000_000_000))
        rng = np.random.default_rng(drop_seed)

        A_mat, S, p, _C, _n, sr = run_baseline1_simple(
            beta_f[i],
            pilot_f[i],
            H_f[i],
            Hhat_f[i],
            cfg,
            rng=rng,
        )

        As.append(A_mat.astype(np.int32))
        Ss.append(S.astype(np.int32))
        ps.append(p.astype(np.float32))
        srs.append(float(sr))

    A_flat = np.stack(As, axis=0)
    S_flat = np.stack(Ss, axis=0)
    p_flat = np.stack(ps, axis=0)
    sr_flat = np.asarray(srs, dtype=np.float32)

    _save_labeled_npz(out_npz, original, A_flat, S_flat, p_flat, sr_flat)

    print(f"Baseline-1 Teacher SR: {np.mean(srs):.3f} ± {np.std(srs):.3f}")