import numpy as np
import tensorflow as tf

from src.sim.sim_config import SimConfig


def set_seed(seed: int):
    """
    設定 NumPy 與 TensorFlow 的隨機種子。
    用於確保 Sionna channel generation、資料產生流程具有可重現性。
    """
    np.random.seed(seed)
    tf.random.set_seed(seed)


def cnormal(shape, rng: np.random.Generator, dtype=np.complex64):
    """
    產生 complex standard normal random variable。

    CN(0,1) = (N(0,1) + jN(0,1)) / sqrt(2)

    Args:
        shape: 輸出矩陣形狀
        rng: numpy random generator
        dtype: complex dtype

    Returns:
        complex Gaussian array
    """
    x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    x = x / np.sqrt(2.0)
    return x.astype(dtype)


def prelog(cfg: SimConfig) -> float:
    """
    Pre-log factor，用來考慮 TDD coherence block 中 pilot overhead。

    Formula:
        prelog = 1 - tau_p / tau_c
    """
    return max(0.0, 1.0 - float(cfg.tau_p) / float(cfg.tau_c))


def assert_feasible(cfg: SimConfig):
    """
    基本參數檢查，避免實驗設定明顯不可行。
    """
    if cfg.K <= 0:
        raise ValueError("K (RB數) 必須 > 0")

    if cfg.Q <= 0:
        raise ValueError("Q (每個 RB 可共用的 UE 數) 必須 > 0")

    if cfg.n_ue <= 0 or cfg.n_ap <= 0:
        raise ValueError("n_ue / n_ap 必須 > 0")

    if cfg.M <= 0:
        raise ValueError("M (每個 AP 的天線數) 必須 > 0")

    if cfg.tau_c <= 0:
        raise ValueError("tau_c 必須 > 0")

    if cfg.tau_p <= 0:
        raise ValueError("tau_p 必須 > 0")

    if cfg.tau_p >= cfg.tau_c:
        print(
            f"[Warning] tau_p={cfg.tau_p} >= tau_c={cfg.tau_c}，"
            "prelog 可能變成 0。"
        )

    if cfg.K * cfg.Q < cfg.n_ue:
        print(
            f"[Warning] 資源吃緊: K*Q={cfg.K * cfg.Q} < U={cfg.n_ue}。"
        )
        print("          系統會做 Admission Control，部分 UE 在該 slot 無法傳輸。")