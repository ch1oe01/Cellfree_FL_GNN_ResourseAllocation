import os
import numpy as np
from tqdm import tqdm

from src.sim.sim_config import SimConfig
from src.core.utils import set_seed, assert_feasible
from src.sim.wireless_network import CellFreeNetwork


def _compute_beta_db_stats(beta_stack: np.ndarray):
    beta_db_all = 10.0 * np.log10(beta_stack + 1e-12)
    mu = float(beta_db_all.mean())
    sigma = float(beta_db_all.std() + 1e-6)
    return mu, sigma


def generate_base_drops(out_path: str, drops: int, cfg: SimConfig):
    """
    只產生物理層 drop，存成 base npz：
      beta, pilot, ue_pos, ap_pos, H, Hhat (narrowband)
      beta_mu_db, beta_sigma_db (for scaling)
    """
    assert_feasible(cfg)
    set_seed(cfg.seed)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    net = CellFreeNetwork(cfg)

    betas, pilots = [], []
    pos_ues, pos_aps = [], []
    Hs, Hhats = [], []

    print(f"Generating BASE drops: {drops}")
    for _ in tqdm(range(drops), desc="Generating base drops"):
        ue_pos, ap_pos, beta, pilot_id, H, Hhat = net.generate_drop(pilot_method="greedy")

        F = H.shape[-1]
        cf = F // 2
        H_nb = H[:, :, :, cf]
        Hhat_nb = Hhat[:, :, :, cf]

        betas.append(beta.astype(np.float32))
        pilots.append(pilot_id.astype(np.int32))
        pos_ues.append(ue_pos.astype(np.float32))
        pos_aps.append(ap_pos.astype(np.float32))
        Hs.append(H_nb.astype(np.complex64))
        Hhats.append(Hhat_nb.astype(np.complex64))

    beta_stack = np.stack(betas)
    mu, sigma = _compute_beta_db_stats(beta_stack)

    np.savez_compressed(
        out_path,
        beta=beta_stack,
        pilot=np.stack(pilots),
        ue_pos=np.stack(pos_ues),
        ap_pos=np.stack(pos_aps),
        H=np.stack(Hs),
        Hhat=np.stack(Hhats),
        beta_mu_db=np.float32(mu),
        beta_sigma_db=np.float32(sigma),
    )

    print(f"Saved BASE drops to: {out_path}")
    print(f"beta_db stats: mu={mu:.3f}, sigma={sigma:.3f}")