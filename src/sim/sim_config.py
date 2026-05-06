# sim_config.py(參數設定)
from dataclasses import dataclass
import numpy as np


@dataclass
class SimConfig:
    seed: int = 1234

    # ---------------------------
    # Topology & Geometry
    # ---------------------------
    area_side: float = 300.0
    n_ap: int = 64
    n_ue: int = 40
    bs_height: float = 10.0
    ut_height: float = 1.5

    # Multi-antenna per AP
    M: int = 4

    # ---------------------------
    # Channel Model (Sionna)
    # ---------------------------
    carrier_frequency: float = 3.5e9
    o2i_model: str = "low"

    # OFDM params
    subcarrier_spacing: float = 30e3
    fft_size: int = 72
    num_time_samples: int = 1
    sampling_frequency: float = 30.72e6

    # Mobility
    ue_speed_mps: float = 5.0
    heading_sigma_rad: float = np.pi / 8
    slot_duration_s: float = 0.5

    # ---------------------------
    # Coherence & Pilots (TDD)
    # ---------------------------
    tau_c: int = 200
    tau_p: int = 16
    p_pilot: float = 0.1  # pilot power (linear)

    # ---------------------------
    # Resource Allocation (RB / Reuse)
    # ---------------------------
    K: int = 20
    Q: int = 2
    TopL: int = 8
    Ca: int = 16

    # ---------------------------
    # Noise & Power Control
    # ---------------------------
    noise_power_lin: float = 1e-13
    pmax: float = 0.1  # 0.1W

    # ---------------------------
    # Optimization Algo (WMMSE / AO)
    # ---------------------------
    ao_iters: int = 6
    wmmse_iters: int = 15

    # RB scheduling cost weights
    lambda_pc: float = 3.0
    lambda_I: float = 0.25

    # Clustering swap
    swap_trials_per_iter: int = 50

    # Monte-Carlo (for stable eval)
    eval_mc: int = 3