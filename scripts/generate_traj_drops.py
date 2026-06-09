# generate_traj_drops.py
import os
import argparse

# 如果你前面遇到 TensorFlow GPU / XLA sqrt 錯誤，可以先強制用 CPU
# 若你確定 GPU 可正常跑，可以把這三行註解掉
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"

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

    # 新增：控制 train/test 場域大小
    ap.add_argument("--area_side_train", type=float, default=300.0)
    ap.add_argument("--area_side_test", type=float, default=300.0)

    # 新增：保留 AP/UE 數量可調，但預設維持你的主線設定
    ap.add_argument("--n_ap", type=int, default=64)
    ap.add_argument("--n_ue", type=int, default=40)

    args = ap.parse_args()

    # =========================
    # Train config
    # =========================
    cfg_train = SimConfig(seed=args.train_seed)
    cfg_train.area_side = float(args.area_side_train)
    cfg_train.n_ap = int(args.n_ap)
    cfg_train.n_ue = int(args.n_ue)

    print("========== Trajectory Train Config ==========")
    print(f"area_side_train = {cfg_train.area_side}")
    print(f"n_ap            = {cfg_train.n_ap}")
    print(f"n_ue            = {cfg_train.n_ue}")
    print(f"T               = {args.T}")
    print(f"train_drops     = {args.train_drops}")
    print("=============================================")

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

    # =========================
    # Test config
    # =========================
    cfg_test = SimConfig(seed=args.test_seed)
    cfg_test.area_side = float(args.area_side_test)
    cfg_test.n_ap = int(args.n_ap)
    cfg_test.n_ue = int(args.n_ue)

    print("========== Trajectory Test Config ==========")
    print(f"area_side_test = {cfg_test.area_side}")
    print(f"n_ap           = {cfg_test.n_ap}")
    print(f"n_ue           = {cfg_test.n_ue}")
    print(f"T              = {args.T}")
    print(f"test_drops     = {args.test_drops}")
    print("============================================")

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