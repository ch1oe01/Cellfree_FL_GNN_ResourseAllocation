import argparse
import os

import numpy as np
import torch
import matplotlib.pyplot as plt

from src.sim.sim_config import SimConfig
from src.models.priority_gnn import PriorityGNN
from src.models.priority_power_gnn import PriorityPowerGNN
from src.phy.common import (
    local_lmmse_combining,
    effective_coupling,
    wmmse_power,
)
from src.core.utils import prelog

from scripts.eval.evaluate_gnn_fl import (
    resolve_npz_files,
    load_labeled_samples,
    build_graph_from_sample,
    priority_greedy_schedule,
    build_base_power_tensor,
)


def per_ue_rate(C, n_eff, S, p, cfg):
    U = cfg.n_ue
    rates = np.zeros((U,), dtype=np.float32)

    groups = [np.where(S[:, k] == 1)[0].tolist() for k in range(cfg.K)]
    pl = prelog(cfg)

    for u in range(U):
        if S[u].sum() == 0:
            rates[u] = 0.0
            continue

        k = int(np.argmax(S[u]))
        users = groups[k]

        sig = p[u] * (np.abs(C[u, u]) ** 2)

        interf = 0.0
        for v in users:
            if v == u:
                continue
            interf += p[v] * (np.abs(C[u, v]) ** 2)

        sinr = float(sig / (interf + float(n_eff[u]) + 1e-12))
        rates[u] = float(pl * np.log2(1.0 + sinr))

    return rates


def compute_rates(H, Hhat, A_mat, S, p, cfg):
    V = local_lmmse_combining(Hhat, A_mat, S, p, cfg)
    C, n_eff = effective_coupling(H, V, A_mat, cfg)
    return per_ue_rate(C, n_eff, S, p, cfg)


def compute_rates_with_wmmse(H, Hhat, A_mat, S, p_init, cfg):
    V = local_lmmse_combining(Hhat, A_mat, S, p_init, cfg)
    C, n_eff = effective_coupling(H, V, A_mat, cfg)

    p_new = wmmse_power(
        C=C,
        n_eff=n_eff,
        S=S,
        p_init=p_init,
        cfg=cfg,
        iters=int(cfg.wmmse_iters),
    )

    V = local_lmmse_combining(Hhat, A_mat, S, p_new, cfg)
    C, n_eff = effective_coupling(H, V, A_mat, cfg)

    return per_ue_rate(C, n_eff, S, p_new, cfg)


def parse_run(run_str):
    """
    Format:
      name|model_type|model_path|power_mode

    model_type:
      priority
      priority_power

    power_mode:
      priority model       : teacher / half / wmmse
      priority_power model : pred / teacher / wmmse
    """
    parts = run_str.split("|")
    if len(parts) != 4:
        raise ValueError(
            "Each --run must be: name|model_type|model_path|power_mode"
        )

    return {
        "name": parts[0],
        "model_type": parts[1],
        "model_path": parts[2],
        "power_mode": parts[3],
    }


def plot_cdf(rate_dict, out_path):
    fig, ax = plt.subplots(figsize=(8, 5))

    for name, rates in rate_dict.items():
        rates = np.asarray(rates, dtype=np.float64)
        rates = rates[np.isfinite(rates)]
        rates = np.sort(rates)

        if rates.size == 0:
            continue

        y = np.arange(1, rates.size + 1) / rates.size
        ax.plot(rates, y, label=name)

    ax.set_xlabel("Per-UE Rate")
    ax.set_ylabel("CDF")
    ax.set_title("CDF of Per-UE Rate")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate(args):
    device = torch.device(
        "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    print(f">>> device: {device}")

    files = resolve_npz_files(args.test_data)
    samples = load_labeled_samples(files, stats_from=args.stats_from)

    beta_all = samples["beta"]
    pilot_all = samples["pilot"]
    ue_pos_all = samples["ue_pos"]
    ap_pos_all = samples["ap_pos"]
    H_all = samples["H"]
    Hhat_all = samples["Hhat"]
    A_all = samples["A"]
    S_all = samples["S"]
    p_all = samples["p"]
    mu = samples["mu"]
    sigma = samples["sigma"]

    Ns, A_dim, U_dim = beta_all.shape
    M_dim = H_all.shape[-1]

    cfg = SimConfig(seed=args.seed)
    cfg.n_ap = int(A_dim)
    cfg.n_ue = int(U_dim)
    cfg.M = int(M_dim)
    cfg.K = int(args.K)
    cfg.Q = int(args.Q)
    cfg.TopL = int(args.TopL)
    cfg.Ca = int(args.Ca)
    cfg.pmax = float(args.pmax)
    cfg.lambda_I = float(args.lambda_I)
    cfg.lambda_pc = float(args.lambda_pc)
    cfg.wmmse_iters = int(args.wmmse_iters)

    Ns = min(Ns, int(args.max_samples)) if args.max_samples > 0 else Ns

    rate_dict = {}

    # Teacher rates
    teacher_rates = []

    for i in range(Ns):
        rates = compute_rates(
            H=H_all[i],
            Hhat=Hhat_all[i],
            A_mat=A_all[i].astype(np.int32),
            S=S_all[i].astype(np.int32),
            p=p_all[i].astype(np.float32),
            cfg=cfg,
        )
        teacher_rates.extend(rates.tolist())

    rate_dict["Teacher"] = np.asarray(teacher_rates, dtype=np.float32)

    runs = [parse_run(r) for r in args.run]

    for run in runs:
        name = run["name"]
        model_type = run["model_type"]
        model_path = run["model_path"]
        power_mode = run["power_mode"]

        print(f">>> Evaluating CDF run: {name}")

        if model_type == "priority":
            model = PriorityGNN(
                in_channels=5,
                hidden_channels=int(args.hidden),
            ).to(device)
        elif model_type == "priority_power":
            model = PriorityPowerGNN(
                in_channels=5,
                hidden_channels=int(args.hidden),
                pmax=float(args.pmax),
                residual_scale=float(args.residual_scale),
            ).to(device)
        else:
            raise ValueError("model_type must be priority or priority_power")

        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()

        all_rates = []

        with torch.no_grad():
            for i in range(Ns):
                beta_i = beta_all[i]
                pilot_i = pilot_all[i]
                ue_pos_i = ue_pos_all[i]
                ap_pos_i = ap_pos_all[i]
                H_i = H_all[i]
                Hhat_i = Hhat_all[i]
                A_i = A_all[i].astype(np.int32)
                S_true_i = S_all[i].astype(np.int32)
                p_true_i = p_all[i].astype(np.float32)

                graph = build_graph_from_sample(
                    beta_i=beta_i,
                    pilot_i=pilot_i,
                    ue_pos_i=ue_pos_i,
                    ap_pos_i=ap_pos_i,
                    A_i=A_i,
                    S_i=S_true_i,
                    p_i=p_true_i,
                    mu=mu,
                    sigma=sigma,
                    topL_edges=int(args.topL_edges),
                    scheduled_bonus=float(args.scheduled_bonus),
                ).to(device)

                if model_type == "priority":
                    pred_priority = model(
                        graph.x,
                        graph.edge_index,
                        graph.edge_weight,
                    ).squeeze(-1)

                    pred_pri_np = pred_priority[graph.train_mask].detach().cpu().numpy()

                    if power_mode == "teacher":
                        p_for_rate = p_true_i
                        use_wmmse = False
                    elif power_mode == "half":
                        p_for_rate = np.full((U_dim,), 0.5 * float(cfg.pmax), dtype=np.float32)
                        use_wmmse = False
                    elif power_mode == "wmmse":
                        p_for_rate = np.full((U_dim,), 0.5 * float(cfg.pmax), dtype=np.float32)
                        use_wmmse = True
                    else:
                        raise ValueError("priority power_mode must be teacher/half/wmmse")

                else:
                    base_power = build_base_power_tensor(
                        num_nodes=int(graph.x.shape[0]),
                        ue_mask=graph.train_mask,
                        pmax=float(args.pmax),
                        mode=args.base_power_mode,
                        const_ratio=float(args.base_power_value),
                        device=device,
                    )

                    pred_priority, pred_power = model(
                        graph.x,
                        graph.edge_index,
                        graph.edge_weight,
                        base_power=base_power,
                    )

                    pred_pri_np = pred_priority[graph.train_mask].detach().cpu().numpy()
                    pred_power_np = pred_power[graph.train_mask].detach().cpu().numpy().astype(np.float32)

                    if power_mode == "pred":
                        p_for_rate = pred_power_np
                        use_wmmse = False
                    elif power_mode == "teacher":
                        p_for_rate = p_true_i
                        use_wmmse = False
                    elif power_mode == "wmmse":
                        p_for_rate = pred_power_np
                        use_wmmse = True
                    else:
                        raise ValueError("priority_power power_mode must be pred/teacher/wmmse")

                S_pred = priority_greedy_schedule(
                    beta=beta_i,
                    pilot_id=pilot_i,
                    A_mat=A_i,
                    priority=pred_pri_np,
                    K=int(cfg.K),
                    Q=int(cfg.Q),
                    lambda_I=float(cfg.lambda_I),
                    lambda_pc=float(cfg.lambda_pc),
                )

                if use_wmmse:
                    rates = compute_rates_with_wmmse(
                        H=H_i,
                        Hhat=Hhat_i,
                        A_mat=A_i,
                        S=S_pred,
                        p_init=p_for_rate,
                        cfg=cfg,
                    )
                else:
                    rates = compute_rates(
                        H=H_i,
                        Hhat=Hhat_i,
                        A_mat=A_i,
                        S=S_pred,
                        p=p_for_rate,
                        cfg=cfg,
                    )

                all_rates.extend(rates.tolist())

        rate_dict[name] = np.asarray(all_rates, dtype=np.float32)

    os.makedirs(args.out_dir, exist_ok=True)

    out_png = os.path.join(args.out_dir, args.out_name)
    plot_cdf(rate_dict, out_png)

    out_npz = os.path.join(args.out_dir, args.out_name.replace(".png", ".npz"))
    np.savez_compressed(out_npz, **rate_dict)

    print(f">>> Saved CDF plot to: {out_png}")
    print(f">>> Saved per-UE rates to: {out_npz}")


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--test_data", type=str, required=True)
    ap.add_argument("--stats_from", type=str, required=True)

    ap.add_argument(
        "--run",
        action="append",
        required=True,
        help="name|model_type|model_path|power_mode",
    )

    ap.add_argument("--out_dir", type=str, default="./cf_data/results/cdf")
    ap.add_argument("--out_name", type=str, default="cdf_per_ue_rate.png")

    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--topL_edges", type=int, default=8)
    ap.add_argument("--scheduled_bonus", type=float, default=1.0)

    ap.add_argument("--pmax", type=float, default=0.1)
    ap.add_argument("--residual_scale", type=float, default=0.35)
    ap.add_argument("--base_power_mode", type=str, default="half")
    ap.add_argument("--base_power_value", type=float, default=0.5)

    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--Q", type=int, default=2)
    ap.add_argument("--TopL", type=int, default=8)
    ap.add_argument("--Ca", type=int, default=16)
    ap.add_argument("--lambda_I", type=float, default=0.25)
    ap.add_argument("--lambda_pc", type=float, default=3.0)
    ap.add_argument("--wmmse_iters", type=int, default=15)

    ap.add_argument("--max_samples", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])

    args = ap.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()