# train_fl_priority.py
import argparse
import os
import copy
import random
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from src.sim.sim_config import SimConfig
from src.datasets.graph_priority import load_and_build_graphs_priority
from src.models.priority_gnn import PriorityGNN


def set_seed(seed: int = 1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    印出每個 client 的資料分布狀況。
    同時支援 IID / noniid_beta / noniid_priority。
    """
    print(">>> Client split summary:")

    for cid, client_data in enumerate(client_sets):
        if len(client_data) == 0:
            print(f"    Client {cid}: empty")
            continue

        edge_means = [float(g.edge_weight.mean().item()) for g in client_data]

        sched_ratios = [
            float(g.scheduled_mask[g.train_mask].float().mean().item())
            for g in client_data
        ]

        priority_means = []
        for g in client_data:
            if hasattr(g, "y_priority"):
                priority_means.append(float(g.y_priority[g.train_mask].mean().item()))

        msg = (
            f"    Client {cid}: n={len(client_data)} | "
            f"edge_w mean={np.mean(edge_means):.4f}, "
            f"edge_w range=[{np.min(edge_means):.4f},{np.max(edge_means):.4f}] | "
            f"sched_ratio mean={np.mean(sched_ratios):.4f}"
        )

        if len(priority_means) > 0:
            msg += (
                f" | priority mean={np.mean(priority_means):.4f}, "
                f"priority range=[{np.min(priority_means):.4f},{np.max(priority_means):.4f}]"
            )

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


def evaluate_priority_model(model, loader, device):
    model.eval()

    total_loss_weighted = 0.0
    total_samples = 0

    mse_sum = 0.0
    mae_sum = 0.0
    corr_sum = 0.0
    pred_sched_ratio_sum = 0.0
    true_sched_ratio_sum = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            pred = model(batch.x, batch.edge_index, batch.edge_weight).squeeze(-1)

            ue_mask = batch.train_mask
            pred_ue = pred[ue_mask]
            y_ue = batch.y_priority[ue_mask]

            loss = F.smooth_l1_loss(pred_ue, y_ue)

            n = int(ue_mask.sum().item())
            total_loss_weighted += float(loss.item()) * n
            total_samples += n

            mse, mae, corr = compute_rank_stats(pred_ue, y_ue)
            mse_sum += mse
            mae_sum += mae
            corr_sum += corr

            pred_sched_ratio_sum += float((pred_ue > 1.0).float().mean().item())
            true_sched_ratio_sum += float(
                batch.scheduled_mask[ue_mask].float().mean().item()
            )

            n_batches += 1

    nb = max(n_batches, 1)

    return {
        "loss": total_loss_weighted / max(total_samples, 1),
        "priority_mse": mse_sum / nb,
        "priority_mae": mae_sum / nb,
        "priority_corr": corr_sum / nb,
        "pred_sched_ratio": pred_sched_ratio_sum / nb,
        "true_sched_ratio": true_sched_ratio_sum / nb,
    }


def local_train_one_client(
    global_model: torch.nn.Module,
    client_dataset,
    device,
    lr: float,
    weight_decay: float,
    local_epochs: int,
    batch_size: int,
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

    mse_sum = 0.0
    mae_sum = 0.0
    corr_sum = 0.0
    pred_sched_ratio_sum = 0.0
    true_sched_ratio_sum = 0.0
    n_batches = 0

    for _ in range(local_epochs):
        for batch in loader:
            batch = batch.to(device)

            opt.zero_grad()

            pred = local_model(
                batch.x,
                batch.edge_index,
                batch.edge_weight,
            ).squeeze(-1)

            ue_mask = batch.train_mask
            pred_ue = pred[ue_mask]
            y_ue = batch.y_priority[ue_mask]

            loss = F.smooth_l1_loss(pred_ue, y_ue)

            if not torch.isfinite(loss):
                raise RuntimeError("Local training loss became NaN/Inf.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(local_model.parameters(), 1.0)
            opt.step()

            n = int(ue_mask.sum().item())
            total_loss_weighted += float(loss.item()) * n
            total_samples += n

            mse, mae, corr = compute_rank_stats(pred_ue.detach(), y_ue.detach())

            mse_sum += mse
            mae_sum += mae
            corr_sum += corr

            pred_sched_ratio_sum += float((pred_ue > 1.0).float().mean().item())
            true_sched_ratio_sum += float(
                batch.scheduled_mask[ue_mask].float().mean().item()
            )

            n_batches += 1

    nb = max(n_batches, 1)

    local_metrics = {
        "loss": total_loss_weighted / max(total_samples, 1),
        "priority_mse": mse_sum / nb,
        "priority_mae": mae_sum / nb,
        "priority_corr": corr_sum / nb,
        "pred_sched_ratio": pred_sched_ratio_sum / nb,
        "true_sched_ratio": true_sched_ratio_sum / nb,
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

    ap.add_argument("--npz", type=str, required=True, help="B1 teacher train npz")
    ap.add_argument("--out", type=str, required=True, help="output global model path")
    ap.add_argument("--stats_from", type=str, default=None)

    ap.add_argument("--topL_edges", type=int, default=8)
    ap.add_argument("--scheduled_bonus", type=float, default=1.0)

    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)

    ap.add_argument("--num_clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local_epochs", type=int, default=1)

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

    args = ap.parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> device: {device}")

    _cfg = SimConfig(seed=args.seed)

    stats_from = args.stats_from if args.stats_from is not None else args.npz

    dataset = load_and_build_graphs_priority(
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

    global_model = PriorityGNN(
        in_channels=5,
        hidden_channels=int(args.hidden),
    ).to(device)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(global_model.state_dict())

    for rnd in range(int(args.rounds)):
        client_states = []
        client_weights = []

        round_loss_sum = 0.0
        round_mse_sum = 0.0
        round_mae_sum = 0.0
        round_corr_sum = 0.0
        round_pred_sched_sum = 0.0
        round_true_sched_sum = 0.0
        num_active_clients = 0

        for cid, client_data in enumerate(client_sets):
            if len(client_data) == 0:
                continue

            local_state, local_n, local_metrics = local_train_one_client(
                global_model=global_model,
                client_dataset=client_data,
                device=device,
                lr=float(args.lr),
                weight_decay=float(args.weight_decay),
                local_epochs=int(args.local_epochs),
                batch_size=int(args.batch_size),
            )

            client_states.append(local_state)
            client_weights.append(local_n)

            round_loss_sum += local_metrics["loss"]
            round_mse_sum += local_metrics["priority_mse"]
            round_mae_sum += local_metrics["priority_mae"]
            round_corr_sum += local_metrics["priority_corr"]
            round_pred_sched_sum += local_metrics["pred_sched_ratio"]
            round_true_sched_sum += local_metrics["true_sched_ratio"]
            num_active_clients += 1

            print(
                f"[Round {rnd + 1:02d}/{args.rounds}] "
                f"Client {cid}: "
                f"n={local_n} | "
                f"loss={local_metrics['loss']:.6f} | "
                f"mse={local_metrics['priority_mse']:.6f} | "
                f"mae={local_metrics['priority_mae']:.6f} | "
                f"corr={local_metrics['priority_corr']:.4f} | "
                f"pred_sched={local_metrics['pred_sched_ratio']:.4f} | "
                f"true_sched={local_metrics['true_sched_ratio']:.4f}"
            )

        if len(client_states) == 0:
            raise RuntimeError("No active clients in this round.")

        new_global_state = fedavg(client_states, client_weights)
        global_model.load_state_dict(new_global_state)

        val_metrics = evaluate_priority_model(global_model, val_loader, device)

        nac = max(num_active_clients, 1)

        print(
            f"[Round {rnd + 1:02d}/{args.rounds}] "
            f"train_loss={round_loss_sum / nac:.6f} | "
            f"train_mse={round_mse_sum / nac:.6f} | "
            f"train_mae={round_mae_sum / nac:.6f} | "
            f"train_corr={round_corr_sum / nac:.4f} | "
            f"train_pred_sched={round_pred_sched_sum / nac:.4f} | "
            f"train_true_sched={round_true_sched_sum / nac:.4f} || "
            f"val_loss={val_metrics['loss']:.6f} | "
            f"val_mse={val_metrics['priority_mse']:.6f} | "
            f"val_mae={val_metrics['priority_mae']:.6f} | "
            f"val_corr={val_metrics['priority_corr']:.4f} | "
            f"val_pred_sched={val_metrics['pred_sched_ratio']:.4f} | "
            f"val_true_sched={val_metrics['true_sched_ratio']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = copy.deepcopy(global_model.state_dict())

    global_model.load_state_dict(best_state)
    torch.save(global_model.state_dict(), args.out)

    print(f">>> Saved best FL global priority model to: {args.out}")
    print(f">>> Best val loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()