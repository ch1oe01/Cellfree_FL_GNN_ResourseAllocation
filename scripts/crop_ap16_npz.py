import argparse
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="uniform", choices=["first", "uniform", "random"])
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    d = np.load(args.inp, allow_pickle=True)
    out = {}

    if "beta" not in d.files:
        raise ValueError(f"{args.inp} does not contain beta")

    beta = d["beta"]

    if beta.ndim == 3:
        # [N, A, U]
        A = beta.shape[1]
        ap_axis_type = "static"
    elif beta.ndim == 4:
        # [N, T, A, U]
        A = beta.shape[2]
        ap_axis_type = "traj"
    else:
        raise ValueError(f"Unsupported beta shape: {beta.shape}")

    if A < 16:
        raise ValueError(f"AP count {A} < 16")

    if args.mode == "first":
        ap_idx = np.arange(16)
    elif args.mode == "uniform":
        ap_idx = np.linspace(0, A - 1, 16, dtype=int)
    else:
        rng = np.random.default_rng(args.seed)
        ap_idx = np.sort(rng.choice(A, size=16, replace=False))

    print(f"Input: {args.inp}")
    print(f"Original AP count: {A}")
    print(f"Selected AP indices: {ap_idx.tolist()}")

    drop_keys = {
        "A", "A_mat", "S", "p", "rho", "priority",
        "y_priority", "y_power", "scheduled_mask"
    }

    for k in d.files:
        x = d[k]

        if k in drop_keys:
            print(f"Drop old label/key after AP reduction: {k}")
            continue

        if k == "beta":
            if x.ndim == 3:
                out[k] = x[:, ap_idx, :]
            elif x.ndim == 4:
                out[k] = x[:, :, ap_idx, :]
            else:
                out[k] = x

        elif k in ["H", "Hhat"]:
            if x.ndim == 4:
                # [N, A, U, M]
                out[k] = x[:, ap_idx, :, :]
            elif x.ndim == 5:
                # [N, T, A, U, M]
                out[k] = x[:, :, ap_idx, :, :]
            else:
                out[k] = x

        elif k == "ap_pos":
            if x.ndim == 2:
                # [A, 3]
                out[k] = x[ap_idx, :]
            elif x.ndim == 3:
                # [N, A, 3]
                out[k] = x[:, ap_idx, :]
            else:
                out[k] = x

        elif k == "adj":
            if x.ndim == 4:
                # [N, T, A, U]
                out[k] = x[:, :, ap_idx, :]
            elif x.ndim == 3:
                # [N, A, U]
                out[k] = x[:, ap_idx, :]
            else:
                out[k] = x

        else:
            out[k] = x

    out["ap16_indices_from_original"] = ap_idx
    np.savez_compressed(args.out, **out)
    print(f"Saved: {args.out}")

if __name__ == "__main__":
    main()
