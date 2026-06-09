# generate_base_drops.py
import argparse

from src.sim.sim_config import SimConfig
from src.sim.drop_generator import generate_base_drops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--drops", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1234)

    # 新增：讓 static 測試可以切換場域大小
    ap.add_argument("--area_side", type=float, default=300.0)
    ap.add_argument("--n_ap", type=int, default=64)
    ap.add_argument("--n_ue", type=int, default=40)

    args = ap.parse_args()

    cfg = SimConfig(seed=args.seed)
    cfg.area_side = float(args.area_side)
    cfg.n_ap = int(args.n_ap)
    cfg.n_ue = int(args.n_ue)

    generate_base_drops(
        out_path=args.out,
        drops=int(args.drops),
        cfg=cfg,
    )


if __name__ == "__main__":
    main()