# generate_traj_drops.py
import argparse

from src.sim.sim_config import SimConfig
from src.sim.traj_generator import generate_trajectory_chunks


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--ofdm", choices=["full", "center"], default="full")
    ap.add_argument("--adj_mode", choices=["topL", "percentile"], default="topL")
    ap.add_argument("--topL", type=int, default=8)
    ap.add_argument("--keep_percent", type=float, default=10.0)

    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--train_drops", type=int, default=100)
    ap.add_argument("--test_drops", type=int, default=30)

    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--store_hhat_only", action="store_true")

    ap.add_argument("--train_seed", type=int, default=1234)
    ap.add_argument("--test_seed", type=int, default=9999)

    ap.add_argument("--train_prefix", type=str, default="./cf_data/traj_train")
    ap.add_argument("--test_prefix", type=str, default="./cf_data/traj_test")

    args = ap.parse_args()

    cfg_train = SimConfig(seed=args.train_seed)
    mu, sigma = generate_trajectory_chunks(
        out_prefix=args.train_prefix,
        drops=args.train_drops,
        time_steps=args.T,
        cfg=cfg_train,
        ofdm=args.ofdm,
        adj_mode=args.adj_mode,
        topL=args.topL,
        keep_percent=args.keep_percent,
        chunk=args.chunk,
        store_hhat_only=args.store_hhat_only,
        norm_params=None,
        compute_stats_on_train=True,
    )

    cfg_test = SimConfig(seed=args.test_seed)
    generate_trajectory_chunks(
        out_prefix=args.test_prefix,
        drops=args.test_drops,
        time_steps=args.T,
        cfg=cfg_test,
        ofdm=args.ofdm,
        adj_mode=args.adj_mode,
        topL=args.topL,
        keep_percent=args.keep_percent,
        chunk=args.chunk,
        store_hhat_only=args.store_hhat_only,
        norm_params=(mu, sigma),
        compute_stats_on_train=False,
    )


if __name__ == "__main__":
    main()