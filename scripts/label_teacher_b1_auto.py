import argparse
import numpy as np

from src.sim.sim_config import SimConfig
from src.datasets.teacher_labeling import label_with_teacher_b1


def infer_AU(base_npz: str):
    d = np.load(base_npz)
    beta = d["beta"]
    A = int(beta.shape[-2])
    U = int(beta.shape[-1])
    return A, U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_npz", type=str, required=True)
    ap.add_argument("--out_npz", type=str, required=True)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    cfg = SimConfig(seed=args.seed)

    A, U = infer_AU(args.base_npz)
    cfg.n_ap = A
    cfg.n_ue = U

    print(f">>> Auto cfg: n_ap={cfg.n_ap}, n_ue={cfg.n_ue}")

    label_with_teacher_b1(
        base_npz=args.base_npz,
        out_npz=args.out_npz,
        cfg=cfg,
    )


if __name__ == "__main__":
    main()
