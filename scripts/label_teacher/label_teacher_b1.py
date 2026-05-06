import argparse
from src.sim.sim_config import SimConfig
from src.datasets.teacher_labeling import label_with_teacher_b1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_npz", type=str, required=True)
    ap.add_argument("--out_npz", type=str, required=True)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    cfg = SimConfig(seed=args.seed)
    label_with_teacher_b1(
        base_npz=args.base_npz,
        out_npz=args.out_npz,
        cfg=cfg,
    )


if __name__ == "__main__":
    main()