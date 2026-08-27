# train_fl_priority_power.py
import argparse
import copy
import csv
import os
import random
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from src.sim.sim_config import SimConfig
from src.datasets.graph_priority_power import load_and_build_graphs_priority_power
from src.models.priority_power_gnn import PriorityPowerGNN


def set_seed(seed: int = 1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_history_csv(history, path):
    """
    Save FL training history to CSV.
    """
    if path is None:
        return

    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if len(history) == 0:
        print(f"[WARN] history is empty, skip saving: {path}")
        return

    keys = list(history[0].keys())

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in history:
            writer.writerow(row)

    print(f">>> Saved FL history CSV to: {path}")


def split_dataset_iid(dataset, num_clients: int, seed: int = 1234):
    """
    IID split:
    隨機打散 dataset 後，平均分給每個 client。
    """
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")

    idx = np.arange(len(dataset))
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)

    splits = np.array_split(idx, num_clients)
    return [[dataset[int(i)] for i in s] for s in splits]


def split_dataset_noniid_by_beta(dataset, num_clients: int, seed: int = 1234):
    """
    Non-IID split by graph average edge_weight.

    edge_weight 來自 AP-UE 邊的 beta 權重。
    平均 edge_weight 越低，代表該 graph 整體通道條件可能較弱。
    """
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")

    scores = []

    for i, g in enumerate(dataset):
        score = float(g.edge_weight.mean().item())
        scores.append((score, i))

    scores.sort(key=lambda x: x[0])
    sorted_idx = [idx for _, idx in scores]

    splits = np.array_split(sorted_idx, num_clients)
    return [[dataset[int(i)] for i in s] for s in splits]


def split_dataset_noniid_by_priority(dataset, num_clients: int, seed: int = 1234):
    """
    Non-IID split by graph average UE priority label.

    每張 graph 用平均 UE priority label 作為排序依據。
    Client 0 會拿到較低 priority 的 samples，
    Client N 會拿到較高 priority 的 samples。
    """
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")

    scores = []

    for i, g in enumerate(dataset):
        if not hasattr(g, "y_priority"):
            raise RuntimeError(
                "Graph missing y_priority. "
                "Priority-based Non-IID requires y_priority field."
            )

        ue_mask = g.train_mask

        if int(ue_mask.sum().item()) == 0:
            score = 0.0
        else:
            score = float(g.y_priority[ue_mask].mean().item())

        scores.append((score, i))

    scores.sort(key=lambda x: x[0])
    sorted_idx = [idx for _, idx in scores]

    splits = np.array_split(sorted_idx, num_clients)
    return [[dataset[int(i)] for i in s] for s in splits]


def summarize_client_split(client_sets):
    """
    印出每個 client 的資料分布。
    同時支援 IID / noniid_beta / noniid_priority。
    """
    print(">>> Client split summary:")

    for cid, client_data in enumerate(client_sets):
        if len(client_data) == 0:
            print(f"    Client {cid}: empty")
            continue

        edge_means = [float(g.edge_weight.mean().item()) for g in client_data]

        priority_means = []
        sched_ratios = []
        power_means = []

        for g in client_data:
            if hasattr(g, "y_priority"):
                priority_means.append(float(g.y_priority[g.train_mask].mean().item()))

            if hasattr(g, "scheduled_mask"):
                sched_ratios.append(
                    float(g.scheduled_mask[g.train_mask].float().mean().item())
                )

            if hasattr(g, "y_power"):
                power_means.append(float(g.y_power[g.train_mask].mean().item()))

        msg = (
            f"    Client {cid}: n={len(client_data)} | "
            f"edge_w mean={np.mean(edge_means):.4f}, "
            f"edge_w range=[{np.min(edge_means):.4f},{np.max(edge_means):.4f}]"
        )

        if len(priority_means) > 0:
            msg += (
                f" | priority mean={np.mean(priority_means):.4f}, "
                f"priority range=[{np.min(priority_means):.4f},{np.max(priority_means):.4f}]"
            )

        if len(sched_ratios) > 0:
            msg += f" | sched_ratio mean={np.mean(sched_ratios):.4f}"

        if len(power_means) > 0:
            msg += f" | power mean={np.mean(power_means):.6f}"

        print(msg)


def compute_rank_stats(pred: torch.Tensor, target: torch.Tensor):
    pred_np = pred.detach().cpu().numpy().astype(np.float64)
    target_np = target.detach().cpu().numpy().astype(np.float64)

    mse = float(np.mean((pred_np - target_np) ** 2))
    mae = float(np.mean(np.abs(pred_np - target_np)))

    if pred_np.size < 2:
        corr = 0.0
    else:
        sp = np.std(pred_np)
        st = np.std(target_np)

        if sp < 1e-12 or st < 1e-12:
            corr = 0.0
        else:
            corr = float(np.corrcoef(pred_np, target_np)[0, 1])

    return mse, mae, corr


def build_base_power(
    num_nodes: int,
    ue_mask: torch.Tensor,
    pmax: float,
    mode: str = "half",
    const_ratio: float = 0.5,
    device="cpu",
):
    base = torch.zeros((num_nodes,), dtype=torch.float32, device=device)

    if mode == "half":
        val = 0.5 * float(pmax)
    elif mode == "full":
        val = 1.0 * float(pmax)
    elif mode == "const":
        val = float(const_ratio) * float(pmax)
    else:
        raise ValueError("base_power_mode must be one of: half, full, const")

    base[ue_mask] = float(val)
    return base


def variance_match_loss(pred: torch.Tensor, target: torch.Tensor):
    """
    避免 power prediction collapse 成常數。
    """
    if pred.numel() <= 1:
        return torch.tensor(0.0, device=pred.device)

    pred_var = torch.var(pred, unbiased=False)
    tgt_var = torch.var(target, unbiased=False)

    return (pred_var - tgt_var) ** 2


def eval_shared_model(
    model,
    loader,
    device,
    cfg: SimConfig,
    lambda_priority: float,
    lambda_power: float,
    lambda_idle_zero: float,
    lambda_sum: float,
    lambda_var: float,
    base_power_mode: str,
    base_power_value: float,
):
    model.eval()

    total_loss_weighted = 0.0
    total_samples = 0

    pri_loss_sum = 0.0
    pwr_loss_sum = 0.0
    idle_zero_sum = 0.0
    sum_loss_sum = 0.0
    var_loss_sum = 0.0

    pri_corr_sum = 0.0
    pwr_mae_sched_sum = 0.0
    pwr_rmse_sched_sum = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            base_power = build_base_power(
                num_nodes=batch.x.shape[0],
                ue_mask=batch.train_mask,
                pmax=float(cfg.pmax),
                mode=base_power_mode,
                const_ratio=float(base_power_value),
                device=device,
            )

            pred_priority, pred_power = model(
                batch.x,
                batch.edge_index,
                batch.edge_weight,
                base_power=base_power,
            )

            ue_mask = batch.train_mask
            sched_mask = batch.train_mask & batch.scheduled_mask
            idle_mask = batch.train_mask & (~batch.scheduled_mask)

            pred_pri_ue = pred_priority[ue_mask]
            y_pri_ue = batch.y_priority[ue_mask]

            loss_priority = F.smooth_l1_loss(pred_pri_ue, y_pri_ue)

            _, _, corr = compute_rank_stats(pred_pri_ue, y_pri_ue)
            pri_corr_sum += corr

            if int(sched_mask.sum().item()) > 0:
                pred_sched = pred_power[sched_mask]
                true_sched = batch.y_power[sched_mask]

                loss_power = F.smooth_l1_loss(pred_sched, true_sched)
                loss_sum = (torch.sum(pred_sched) - torch.sum(true_sched)) ** 2
                loss_var = variance_match_loss(pred_sched, true_sched)

                diff_sched = pred_sched - true_sched
                pwr_mae_sched = torch.mean(torch.abs(diff_sched)).item()
                pwr_rmse_sched = torch.sqrt(torch.mean(diff_sched ** 2)).item()

            else:
                loss_power = torch.tensor(0.0, device=device)
                loss_sum = torch.tensor(0.0, device=device)
                loss_var = torch.tensor(0.0, device=device)

                pwr_mae_sched = 0.0
                pwr_rmse_sched = 0.0

            if int(idle_mask.sum().item()) > 0:
                loss_idle_zero = torch.mean(pred_power[idle_mask] ** 2)
            else:
                loss_idle_zero = torch.tensor(0.0, device=device)

            loss = (
                float(lambda_priority) * loss_priority
                + float(lambda_power) * loss_power
                + float(lambda_idle_zero) * loss_idle_zero
                + float(lambda_sum) * loss_sum
                + float(lambda_var) * loss_var
            )

            n = int(ue_mask.sum().item())
            total_loss_weighted += float(loss.item()) * n
            total_samples += n

            pri_loss_sum += float(loss_priority.item())
            pwr_loss_sum += float(loss_power.item())
            idle_zero_sum += float(loss_idle_zero.item())
            sum_loss_sum += float(loss_sum.item())
            var_loss_sum += float(loss_var.item())

            pwr_mae_sched_sum += float(pwr_mae_sched)
            pwr_rmse_sched_sum += float(pwr_rmse_sched)

            n_batches += 1

    nb = max(n_batches, 1)

    return {
        "loss": total_loss_weighted / max(total_samples, 1),
        "priority_loss": pri_loss_sum / nb,
        "power_loss": pwr_loss_sum / nb,
        "idle_zero_loss": idle_zero_sum / nb,
        "sum_loss": sum_loss_sum / nb,
        "var_loss": var_loss_sum / nb,
        "priority_corr": pri_corr_sum / nb,
        "power_mae_sched": pwr_mae_sched_sum / nb,
        "power_rmse_sched": pwr_rmse_sched_sum / nb,
    }


def local_train_one_client(
    global_model,
    client_dataset,
    device,
    cfg: SimConfig,
    lr: float,
    weight_decay: float,
    local_epochs: int,
    batch_size: int,
    lambda_priority: float,
    lambda_power: float,
    lambda_idle_zero: float,
    lambda_sum: float,
    lambda_var: float,
    base_power_mode: str,
    base_power_value: float,
    power_warmup_scale: float,
):
    local_model = copy.deepcopy(global_model).to(device)
    local_model.train()

    loader = DataLoader(client_dataset, batch_size=batch_size, shuffle=True)

    opt = torch.optim.Adam(
        local_model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    total_loss_weighted = 0.0
    total_samples = 0

    pri_loss_sum = 0.0
    pwr_loss_sum = 0.0
    idle_zero_sum = 0.0
    sum_loss_sum = 0.0
    var_loss_sum = 0.0

    pri_corr_sum = 0.0
    pwr_mae_sched_sum = 0.0
    pwr_rmse_sched_sum = 0.0
    n_batches = 0

    for _ in range(local_epochs):
        for batch in loader:
            batch = batch.to(device)

            opt.zero_grad()

            base_power = build_base_power(
                num_nodes=batch.x.shape[0],
                ue_mask=batch.train_mask,
                pmax=float(cfg.pmax),
                mode=base_power_mode,
                const_ratio=float(base_power_value),
                device=device,
            )

            pred_priority, pred_power = local_model(
                batch.x,
                batch.edge_index,
                batch.edge_weight,
                base_power=base_power,
            )

            ue_mask = batch.train_mask
            sched_mask = batch.train_mask & batch.scheduled_mask
            idle_mask = batch.train_mask & (~batch.scheduled_mask)

            pred_pri_ue = pred_priority[ue_mask]
            y_pri_ue = batch.y_priority[ue_mask]

            loss_priority = F.smooth_l1_loss(pred_pri_ue, y_pri_ue)

            _, _, corr = compute_rank_stats(
                pred_pri_ue.detach(),
                y_pri_ue.detach(),
            )
            pri_corr_sum += corr

            if int(sched_mask.sum().item()) > 0:
                pred_sched = pred_power[sched_mask]
                true_sched = batch.y_power[sched_mask]

                loss_power = F.smooth_l1_loss(pred_sched, true_sched)
                loss_sum = (torch.sum(pred_sched) - torch.sum(true_sched)) ** 2
                loss_var = variance_match_loss(pred_sched, true_sched)

                diff_sched = pred_sched.detach() - true_sched.detach()
                pwr_mae_sched = torch.mean(torch.abs(diff_sched)).item()
                pwr_rmse_sched = torch.sqrt(torch.mean(diff_sched ** 2)).item()

            else:
                loss_power = torch.tensor(0.0, device=device)
                loss_sum = torch.tensor(0.0, device=device)
                loss_var = torch.tensor(0.0, device=device)

                pwr_mae_sched = 0.0
                pwr_rmse_sched = 0.0

            if int(idle_mask.sum().item()) > 0:
                loss_idle_zero = torch.mean(pred_power[idle_mask] ** 2)
            else:
                loss_idle_zero = torch.tensor(0.0, device=device)

            loss = (
                float(lambda_priority) * loss_priority
                + power_warmup_scale * float(lambda_power) * loss_power
                + power_warmup_scale * float(lambda_idle_zero) * loss_idle_zero
                + power_warmup_scale * float(lambda_sum) * loss_sum
                + power_warmup_scale * float(lambda_var) * loss_var
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Local training loss became NaN/Inf.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(local_model.parameters(), 1.0)
            opt.step()

            n = int(ue_mask.sum().item())

            total_loss_weighted += float(loss.item()) * n
            total_samples += n

            pri_loss_sum += float(loss_priority.item())
            pwr_loss_sum += float(loss_power.item())
            idle_zero_sum += float(loss_idle_zero.item())
            sum_loss_sum += float(loss_sum.item())
            var_loss_sum += float(loss_var.item())

            pwr_mae_sched_sum += float(pwr_mae_sched)
            pwr_rmse_sched_sum += float(pwr_rmse_sched)

            n_batches += 1

    nb = max(n_batches, 1)

    local_metrics = {
        "loss": total_loss_weighted / max(total_samples, 1),
        "priority_loss": pri_loss_sum / nb,
        "power_loss": pwr_loss_sum / nb,
        "idle_zero_loss": idle_zero_sum / nb,
        "sum_loss": sum_loss_sum / nb,
        "var_loss": var_loss_sum / nb,
        "priority_corr": pri_corr_sum / nb,
        "power_mae_sched": pwr_mae_sched_sum / nb,
        "power_rmse_sched": pwr_rmse_sched_sum / nb,
    }

    return copy.deepcopy(local_model.state_dict()), len(client_dataset), local_metrics


def fedavg(state_dicts, weights):
    if len(state_dicts) == 0:
        raise ValueError("state_dicts must not be empty")

    if len(state_dicts) != len(weights):
        raise ValueError("state_dicts and weights must have the same length")

    total_weight = float(np.sum(weights))

    if total_weight <= 0:
        raise ValueError("Sum of client weights must be positive")

    avg_state = OrderedDict()
    keys = state_dicts[0].keys()

    for k in keys:
        avg_param = None

        for sd, w in zip(state_dicts, weights):
            t = sd[k].detach().float() * (float(w) / total_weight)

            if avg_param is None:
                avg_param = t.clone()
            else:
                avg_param += t

        avg_state[k] = avg_param

    return avg_state


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--npz", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--stats_from", type=str, default=None)
    ap.add_argument("--history_csv", type=str, default=None)

    ap.add_argument("--topL_edges", type=int, default=8)
    ap.add_argument("--scheduled_bonus", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=64)

    ap.add_argument("--num_clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--clients_per_round", type=int, default=None)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=8)

    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument(
        "--split_mode",
        type=str,
        default="iid",
        choices=["iid", "noniid_beta", "noniid_priority"],
        help=(
            "Client data split mode. "
            "iid: random split, "
            "noniid_beta: split by average edge weight, "
            "noniid_priority: split by average UE priority label."
        ),
    )

    ap.add_argument("--lambda_priority", type=float, default=1.0)
    ap.add_argument("--lambda_power", type=float, default=3.0)
    ap.add_argument("--lambda_idle_zero", type=float, default=1.0)
    ap.add_argument("--lambda_sum", type=float, default=0.2)
    ap.add_argument("--lambda_var", type=float, default=1.0)

    ap.add_argument(
        "--base_power_mode",
        type=str,
        default="half",
        choices=["half", "full", "const"],
    )
    ap.add_argument("--base_power_value", type=float, default=0.5)
    ap.add_argument("--residual_scale", type=float, default=0.35)
    ap.add_argument("--power_warmup_rounds", type=int, default=5)

    args = ap.parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> device: {device}")

    cfg = SimConfig(seed=args.seed)

    stats_from = args.stats_from if args.stats_from is not None else args.npz

    dataset = load_and_build_graphs_priority_power(
        args.npz,
        topL_edges=int(args.topL_edges),
        stats_from=stats_from,
        scheduled_bonus=float(args.scheduled_bonus),
    )

    if len(dataset) < 2:
        raise ValueError("Dataset too small for train/val split.")

    idx = np.random.permutation(len(dataset))
    dataset = [dataset[i] for i in idx]

    n_total = len(dataset)
    n_val = max(1, int(round(float(args.val_ratio) * n_total)))
    n_train = n_total - n_val

    if n_train <= 0:
        raise ValueError("val_ratio too large; no training samples left.")

    train_set = dataset[:n_train]
    val_set = dataset[n_train:]

    if len(train_set) < int(args.num_clients):
        raise ValueError(
            f"Training set too small ({len(train_set)}) "
            f"for num_clients={args.num_clients}"
        )

    if args.split_mode == "iid":
        client_sets = split_dataset_iid(
            train_set,
            num_clients=int(args.num_clients),
            seed=args.seed,
        )

    elif args.split_mode == "noniid_beta":
        client_sets = split_dataset_noniid_by_beta(
            train_set,
            num_clients=int(args.num_clients),
            seed=args.seed,
        )

    elif args.split_mode == "noniid_priority":
        client_sets = split_dataset_noniid_by_priority(
            train_set,
            num_clients=int(args.num_clients),
            seed=args.seed,
        )

    else:
        raise ValueError(f"Unknown split_mode: {args.split_mode}")

    val_loader = DataLoader(
        val_set,
        batch_size=int(args.batch_size),
        shuffle=False,
    )

    print(f">>> total graphs: {n_total} | train: {len(train_set)} | val: {len(val_set)}")
    print(f">>> split_mode={args.split_mode}")
    print(
        f">>> num_clients={args.num_clients}, "
        f"rounds={args.rounds}, "
        f"local_epochs={args.local_epochs}"
    )

    summarize_client_split(client_sets)

    global_model = PriorityPowerGNN(
        in_channels=5,
        hidden_channels=int(args.hidden),
        pmax=float(cfg.pmax),
        residual_scale=float(args.residual_scale),
    ).to(device)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(global_model.state_dict())
    history = []

    for rnd in range(int(args.rounds)):
        power_scale = 1.0 if rnd >= int(args.power_warmup_rounds) else 0.2

        client_states = []
        client_weights = []

        round_loss_sum = 0.0
        round_pri_sum = 0.0
        round_pwr_sum = 0.0
        round_idle_sum = 0.0
        round_sumloss_sum = 0.0
        round_var_sum = 0.0
        round_corr_sum = 0.0
        round_mae_sum = 0.0
        round_rmse_sum = 0.0
        num_active_clients = 0

        active_client_ids = [i for i, c in enumerate(client_sets) if len(c) > 0]

        if args.clients_per_round is None:
            selected_client_ids = active_client_ids
        else:
            m = min(int(args.clients_per_round), len(active_client_ids))
            rng_round = np.random.default_rng(int(args.seed) + int(rnd))
            selected_client_ids = sorted(
                rng_round.choice(active_client_ids, size=m, replace=False).tolist()
            )

        print(f">>> selected_clients={selected_client_ids}")

        for cid in selected_client_ids:
            client_data = client_sets[cid]
            if len(client_data) == 0:
                continue
            local_state, local_n, local_metrics = local_train_one_client(
                global_model=global_model,
                client_dataset=client_data,
                device=device,
                cfg=cfg,
                lr=float(args.lr),
                weight_decay=float(args.weight_decay),
                local_epochs=int(args.local_epochs),
                batch_size=int(args.batch_size),
                lambda_priority=float(args.lambda_priority),
                lambda_power=float(args.lambda_power),
                lambda_idle_zero=float(args.lambda_idle_zero),
                lambda_sum=float(args.lambda_sum),
                lambda_var=float(args.lambda_var),
                base_power_mode=args.base_power_mode,
                base_power_value=float(args.base_power_value),
                power_warmup_scale=power_scale,
            )

            client_states.append(local_state)
            client_weights.append(local_n)

            round_loss_sum += local_metrics["loss"]
            round_pri_sum += local_metrics["priority_loss"]
            round_pwr_sum += local_metrics["power_loss"]
            round_idle_sum += local_metrics["idle_zero_loss"]
            round_sumloss_sum += local_metrics["sum_loss"]
            round_var_sum += local_metrics["var_loss"]
            round_corr_sum += local_metrics["priority_corr"]
            round_mae_sum += local_metrics["power_mae_sched"]
            round_rmse_sum += local_metrics["power_rmse_sched"]

            num_active_clients += 1

            print(
                f"[Round {rnd + 1:02d}/{args.rounds}] "
                f"Client {cid}: "
                f"n={local_n} | "
                f"loss={local_metrics['loss']:.6f} | "
                f"pri={local_metrics['priority_loss']:.6f} | "
                f"pwr={local_metrics['power_loss']:.6f} | "
                f"idle0={local_metrics['idle_zero_loss']:.6f} | "
                f"sum={local_metrics['sum_loss']:.6f} | "
                f"var={local_metrics['var_loss']:.6f} | "
                f"corr={local_metrics['priority_corr']:.4f} | "
                f"p_mae={local_metrics['power_mae_sched']:.6f} | "
                f"p_rmse={local_metrics['power_rmse_sched']:.6f}"
            )

        if len(client_states) == 0:
            raise RuntimeError("No active clients in this round.")

        new_global_state = fedavg(client_states, client_weights)
        global_model.load_state_dict(new_global_state)

        val_metrics = eval_shared_model(
            model=global_model,
            loader=val_loader,
            device=device,
            cfg=cfg,
            lambda_priority=float(args.lambda_priority),
            lambda_power=float(args.lambda_power),
            lambda_idle_zero=float(args.lambda_idle_zero),
            lambda_sum=float(args.lambda_sum),
            lambda_var=float(args.lambda_var),
            base_power_mode=args.base_power_mode,
            base_power_value=float(args.base_power_value),
        )

        nac = max(num_active_clients, 1)

        train_loss = round_loss_sum / nac
        train_pri = round_pri_sum / nac
        train_pwr = round_pwr_sum / nac
        train_idle0 = round_idle_sum / nac
        train_sum = round_sumloss_sum / nac
        train_var = round_var_sum / nac
        train_corr = round_corr_sum / nac
        train_p_mae = round_mae_sum / nac
        train_p_rmse = round_rmse_sum / nac

        history.append(
            {
                "round": rnd + 1,
                "power_scale": power_scale,
                "train_loss": train_loss,
                "train_priority_loss": train_pri,
                "train_power_loss": train_pwr,
                "train_idle_zero_loss": train_idle0,
                "train_sum_loss": train_sum,
                "train_var_loss": train_var,
                "train_priority_corr": train_corr,
                "train_power_mae_sched": train_p_mae,
                "train_power_rmse_sched": train_p_rmse,
                "val_loss": val_metrics["loss"],
                "val_priority_loss": val_metrics["priority_loss"],
                "val_power_loss": val_metrics["power_loss"],
                "val_idle_zero_loss": val_metrics["idle_zero_loss"],
                "val_sum_loss": val_metrics["sum_loss"],
                "val_var_loss": val_metrics["var_loss"],
                "val_priority_corr": val_metrics["priority_corr"],
                "val_power_mae_sched": val_metrics["power_mae_sched"],
                "val_power_rmse_sched": val_metrics["power_rmse_sched"],
            }
        )

        print(
            f"[Round {rnd + 1:02d}/{args.rounds}] "
            f"power_scale={power_scale:.2f} | "
            f"train_loss={train_loss:.6f} | "
            f"train_pri={train_pri:.6f} | "
            f"train_pwr={train_pwr:.6f} | "
            f"train_idle0={train_idle0:.6f} | "
            f"train_sum={train_sum:.6f} | "
            f"train_var={train_var:.6f} | "
            f"train_corr={train_corr:.4f} | "
            f"train_p_mae={train_p_mae:.6f} | "
            f"train_p_rmse={train_p_rmse:.6f} || "
            f"val_loss={val_metrics['loss']:.6f} | "
            f"val_pri={val_metrics['priority_loss']:.6f} | "
            f"val_pwr={val_metrics['power_loss']:.6f} | "
            f"val_idle0={val_metrics['idle_zero_loss']:.6f} | "
            f"val_sum={val_metrics['sum_loss']:.6f} | "
            f"val_var={val_metrics['var_loss']:.6f} | "
            f"val_corr={val_metrics['priority_corr']:.4f} | "
            f"val_p_mae={val_metrics['power_mae_sched']:.6f} | "
            f"val_p_rmse={val_metrics['power_rmse_sched']:.6f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = copy.deepcopy(global_model.state_dict())

    global_model.load_state_dict(best_state)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    torch.save(global_model.state_dict(), args.out)

    save_history_csv(history, args.history_csv)

    print(f">>> Saved best FL shared priority+power model to: {args.out}")
    print(f">>> Best val loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()