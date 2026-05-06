# generate_base_drops.py
import argparse

from src.sim.sim_config import SimConfig
from src.sim.drop_generator import generate_base_drops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--drops", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1234)

    args = ap.parse_args()

    cfg = SimConfig(seed=args.seed)
    generate_base_drops(
        out_path=args.out,
        drops=int(args.drops),
        cfg=cfg,
    )


if __name__ == "__main__":
    main()