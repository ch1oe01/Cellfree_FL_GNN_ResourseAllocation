import argparse

from src.sim.sim_config import SimConfig
from src.sim.traj_generator import generate_trajectory_chunks


def apply_overrides(cfg: SimConfig, args):
    cfg.n_ue = int(args.n_ue)
    cfg.n_ap = int(args.n_ap)
    cfg.M = int(args.M)

    cfg.K = int(args.K)
    cfg.Q = int(args.Q)
    cfg.TopL = int(args.TopL)
    cfg.Ca = int(args.Ca)

    cfg.pmax = float(args.pmax)
    cfg.noise_power_lin = float(args.noise_power_lin)

    cfg.ue_speed_mps = float(args.ue_speed_mps)
    cfg.slot_duration_s = float(args.slot_duration_s)

    cfg.wmmse_iters = int(args.wmmse_iters)
    cfg.lambda_I = float(args.lambda_I)
    cfg.lambda_pc = float(args.lambda_pc)

    return cfg


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--ofdm", choices=["full", "center"], default="center")
    ap.add_argument("--adj_mode", choices=["topL", "percentile"], default="topL")
    ap.add_argument("--topL", type=int, default=8)
    ap.add_argument("--keep_percent", type=float, default=10.0)

    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--train_drops", type=int, default=300)
    ap.add_argument("--test_drops", type=int, default=100)

    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--store_hhat_only", action="store_true")

    ap.add_argument("--train_seed", type=int, default=1234)
    ap.add_argument("--test_seed", type=int, default=9999)

    ap.add_argument("--train_prefix", type=str, required=True)
    ap.add_argument("--test_prefix", type=str, required=True)

    ap.add_argument("--n_ue", type=int, default=40)
    ap.add_argument("--n_ap", type=int, default=64)
    ap.add_argument("--M", type=int, default=4)

    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--Q", type=int, default=2)
    ap.add_argument("--TopL", type=int, default=8)
    ap.add_argument("--Ca", type=int, default=16)

    ap.add_argument("--pmax", type=float, default=0.1)
    ap.add_argument("--noise_power_lin", type=float, default=1e-13)

    ap.add_argument("--ue_speed_mps", type=float, default=5.0)
    ap.add_argument("--slot_duration_s", type=float, default=0.5)

    ap.add_argument("--wmmse_iters", type=int, default=15)
    ap.add_argument("--lambda_I", type=float, default=0.25)
    ap.add_argument("--lambda_pc", type=float, default=3.0)

    args = ap.parse_args()

    cfg_train = SimConfig(seed=int(args.train_seed))
    cfg_train = apply_overrides(cfg_train, args)

    print(">>> Traj custom TRAIN config")
    print(f"U={cfg_train.n_ue}, A={cfg_train.n_ap}, M={cfg_train.M}")
    print(f"K={cfg_train.K}, Q={cfg_train.Q}, K*Q={cfg_train.K * cfg_train.Q}")
    print(f"T={args.T}, train_drops={args.train_drops}")

    mu, sigma = generate_trajectory_chunks(
        out_prefix=args.train_prefix,
        drops=int(args.train_drops),
        time_steps=int(args.T),
        cfg=cfg_train,
        ofdm=args.ofdm,
        adj_mode=args.adj_mode,
        topL=int(args.topL),
        keep_percent=float(args.keep_percent),
        chunk=int(args.chunk),
        store_hhat_only=bool(args.store_hhat_only),
        norm_params=None,
        compute_stats_on_train=True,
    )

    cfg_test = SimConfig(seed=int(args.test_seed))
    cfg_test = apply_overrides(cfg_test, args)

    print(">>> Traj custom TEST config")
    print(f"U={cfg_test.n_ue}, A={cfg_test.n_ap}, M={cfg_test.M}")
    print(f"K={cfg_test.K}, Q={cfg_test.Q}, K*Q={cfg_test.K * cfg_test.Q}")
    print(f"T={args.T}, test_drops={args.test_drops}")

    generate_trajectory_chunks(
        out_prefix=args.test_prefix,
        drops=int(args.test_drops),
        time_steps=int(args.T),
        cfg=cfg_test,
        ofdm=args.ofdm,
        adj_mode=args.adj_mode,
        topL=int(args.topL),
        keep_percent=float(args.keep_percent),
        chunk=int(args.chunk),
        store_hhat_only=bool(args.store_hhat_only),
        norm_params=(mu, sigma),
        compute_stats_on_train=False,
    )


if __name__ == "__main__":
    main()