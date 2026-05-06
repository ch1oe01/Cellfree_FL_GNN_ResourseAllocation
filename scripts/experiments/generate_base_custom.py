import argparse

from src.sim.sim_config import SimConfig
from src.sim.drop_generator import generate_base_drops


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

    cfg.ao_iters = int(args.ao_iters)
    cfg.wmmse_iters = int(args.wmmse_iters)

    cfg.lambda_I = float(args.lambda_I)
    cfg.lambda_pc = float(args.lambda_pc)

    return cfg


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--drops", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument("--n_ue", type=int, default=40)
    ap.add_argument("--n_ap", type=int, default=64)
    ap.add_argument("--M", type=int, default=4)

    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--Q", type=int, default=2)
    ap.add_argument("--TopL", type=int, default=8)
    ap.add_argument("--Ca", type=int, default=16)

    ap.add_argument("--pmax", type=float, default=0.1)
    ap.add_argument("--noise_power_lin", type=float, default=1e-13)

    ap.add_argument("--ao_iters", type=int, default=6)
    ap.add_argument("--wmmse_iters", type=int, default=15)

    ap.add_argument("--lambda_I", type=float, default=0.25)
    ap.add_argument("--lambda_pc", type=float, default=3.0)

    args = ap.parse_args()

    cfg = SimConfig(seed=int(args.seed))
    cfg = apply_overrides(cfg, args)

    print(">>> Custom SimConfig")
    print(f"n_ap={cfg.n_ap}, n_ue={cfg.n_ue}, M={cfg.M}")
    print(f"K={cfg.K}, Q={cfg.Q}, K*Q={cfg.K * cfg.Q}")
    print(f"TopL={cfg.TopL}, Ca={cfg.Ca}")
    print(f"pmax={cfg.pmax}")

    generate_base_drops(
        out_path=args.out,
        drops=int(args.drops),
        cfg=cfg,
    )


if __name__ == "__main__":
    main()