# train_fl_traj_priority_power.py
import argparse
import copy
import csv
import glob
import os
import random
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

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


def resolve_part_files(prefix_or_glob: str):
    if "*" in prefix_or_glob or "?" in prefix_or_glob or "[" in prefix_or_glob:
        files = sorted(glob.glob(prefix_or_glob))
    else:
        files = sorted(glob.glob(prefix_or_glob + ".part*.npz"))

    if len(files) == 0:
        raise FileNotFoundError(f"No trajectory part files found for: {prefix_or_glob}")

    return files


def load_npz_stats(npz_path: str):
    d = np.load(npz_path)

    if "beta_mu_db" in d.files and "beta_sigma_db" in d.files:
        mu = float(d["beta_mu_db"])
        sigma = float(d["beta_sigma_db"])
    else:
        beta = d["beta"].astype(np.float32)
        beta_db = 10.0 * np.log10(beta + 1e-12)
        mu = float(np.mean(beta_db))
        sigma = float(np.std(beta_db))

    sigma = max(sigma, 1e-6)
    return mu, sigma


def _normalize_01(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = x.astype(np.float32)
    mn = float(np.min(x))
    mx = float(np.max(x))

    if mx - mn < eps:
        return np.zeros_like(x, dtype=np.float32)

    return ((x - mn) / (mx - mn + eps)).astype(np.float32)


def flatten_traj_array(arr: np.ndarray, sample_tail_dims: int):
    if arr.ndim < sample_tail_dims:
        raise ValueError(
            f"Array ndim={arr.ndim} smaller than sample_tail_dims={sample_tail_dims}, "
            f"shape={arr.shape}"
        )

    if arr.ndim == sample_tail_dims:
        return arr.reshape((1,) + arr.shape)

    lead = int(np.prod(arr.shape[:-sample_tail_dims]))
    return arr.reshape((lead,) + arr.shape[-sample_tail_dims:])


def flatten_positions_for_traj(
    beta: np.ndarray,
    ue_pos: np.ndarray,
    ap_pos: np.ndarray,
):
    if beta.ndim == 3:
        if ue_pos.ndim != 3 or ap_pos.ndim != 3:
            raise ValueError(
                f"For beta.ndim=3, expected ue_pos/ap_pos 3D. "
                f"Got ue_pos={ue_pos.shape}, ap_pos={ap_pos.shape}"
            )
        return ue_pos, ap_pos

    if beta.ndim != 4:
        raise ValueError(f"Unsupported beta shape for positions: {beta.shape}")

    N, T, A, U = beta.shape

    if ue_pos.ndim == 4:
        if ue_pos.shape[0] != N or ue_pos.shape[1] != T:
            raise ValueError(
                f"ue_pos shape mismatch: beta={beta.shape}, ue_pos={ue_pos.shape}"
            )
        ue_pos_f = ue_pos.reshape(N * T, U, 3)

    elif ue_pos.ndim == 3:
        if ue_pos.shape[0] != N:
            raise ValueError(
                f"ue_pos shape mismatch for broadcast: "
                f"beta={beta.shape}, ue_pos={ue_pos.shape}"
            )

        ue_pos_expand = np.repeat(ue_pos[:, None, :, :], T, axis=1)
        ue_pos_f = ue_pos_expand.reshape(N * T, U, 3)

    else:
        raise ValueError(f"Unsupported ue_pos shape: {ue_pos.shape}")

    if ap_pos.ndim == 4:
        if ap_pos.shape[0] != N or ap_pos.shape[1] != T:
            raise ValueError(
                f"ap_pos shape mismatch: beta={beta.shape}, ap_pos={ap_pos.shape}"
            )
        ap_pos_f = ap_pos.reshape(N * T, A, 3)

    elif ap_pos.ndim == 3:
        if ap_pos.shape[0] != N:
            raise ValueError(
                f"ap_pos shape mismatch for broadcast: "
                f"beta={beta.shape}, ap_pos={ap_pos.shape}"
            )

        ap_pos_expand = np.repeat(ap_pos[:, None, :, :], T, axis=1)
        ap_pos_f = ap_pos_expand.reshape(N * T, A, 3)

    else:
        raise ValueError(f"Unsupported ap_pos shape: {ap_pos.shape}")

    return ue_pos_f, ap_pos_f


def build_priority_target(
    beta: np.ndarray,
    A_mat: np.ndarray,
    S: np.ndarray,
    scheduled_bonus: float,
):
    U, A = A_mat.shape
    cluster_gain = np.zeros((U,), dtype=np.float32)

    for u in range(U):
        cluster_gain[u] = float(np.sum(A_mat[u] * beta[:, u]))

    gain_norm = _normalize_01(cluster_gain)
    is_scheduled = (S.sum(axis=1) > 0).astype(np.float32)

    y_pri = gain_norm + float(scheduled_bonus) * is_scheduled
    return y_pri.astype(np.float32)


def build_graphs_priority_power_from_labeled_npz(
    npz_path: str,
    stats_from: str,
    topL_edges: int = 8,
    scheduled_bonus: float = 1.0,
):
    d = np.load(npz_path)

    required = ["beta", "pilot", "ue_pos", "ap_pos", "A", "S", "p"]

    for key in required:
        if key not in d.files:
            raise KeyError(f"{npz_path} missing required field: {key}")

    beta = d["beta"]
    pilot = d["pilot"]
    ue_pos = d["ue_pos"]
    ap_pos = d["ap_pos"]
    A_all = d["A"]
    S_all = d["S"]
    p_all = d["p"]

    mu, sigma = load_npz_stats(stats_from)
    sigma = max(float(sigma), 1e-6)

    beta_f = flatten_traj_array(beta, 2)
    pilot_f = flatten_traj_array(pilot, 1)
    A_f = flatten_traj_array(A_all, 2)
    S_f = flatten_traj_array(S_all, 2)
    p_f = flatten_traj_array(p_all, 1)

    ue_pos_f, ap_pos_f = flatten_positions_for_traj(beta, ue_pos, ap_pos)

    Ns, A, U = beta_f.shape

    tau_p = int(np.max(pilot_f) + 1) if pilot_f.size > 0 else 1
    tau_p = max(tau_p, 1)

    topL_edges = int(topL_edges)
    topL_edges = max(1, min(topL_edges, A))

    dataset = []

    for i in range(Ns):
        beta_i = beta_f[i]
        pilot_i = pilot_f[i]
        ue_pos_i = ue_pos_f[i]
        ap_pos_i = ap_pos_f[i]
        A_i = A_f[i]
        S_i = S_f[i]
        p_i = p_f[i]

        num_nodes = A + U
        x = np.zeros((num_nodes, 5), dtype=np.float32)

        # AP nodes
        x[:A, 0] = 0.0
        x[:A, 1:4] = ap_pos_i / 1000.0
        x[:A, 4] = 0.0

        # UE nodes
        x[A:, 0] = 1.0
        x[A:, 1:4] = ue_pos_i / 1000.0
        x[A:, 4] = (
            pilot_i.astype(np.float32) / max(tau_p - 1, 1)
        ).astype(np.float32)

        beta_db = 10.0 * np.log10(beta_i + 1e-12)
        z = (beta_db - mu) / sigma
        beta_w = 1.0 / (1.0 + np.exp(-z))
        beta_w = np.clip(beta_w, 1e-4, 1.0).astype(np.float32)

        edge_indices = []
        edge_weights = []

        for u in range(U):
            ap_idx = np.argsort(-beta_i[:, u])[:topL_edges]
            ue_idx = A + u

            for a in ap_idx:
                w = float(beta_w[a, u])

                edge_indices.append([int(a), int(ue_idx)])
                edge_indices.append([int(ue_idx), int(a)])
                edge_weights.extend([w, w])

        if len(edge_indices) == 0:
            raise RuntimeError(f"Graph {i} has zero edges. Check topL_edges or beta.")

        edge_index = torch.tensor(
            edge_indices,
            dtype=torch.long,
        ).t().contiguous()

        edge_weight = torch.tensor(edge_weights, dtype=torch.float32)

        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[A:] = True

        y_priority = build_priority_target(
            beta=beta_i,
            A_mat=A_i,
            S=S_i,
            scheduled_bonus=scheduled_bonus,
        )

        y_pri = np.zeros((num_nodes,), dtype=np.float32)
        y_pri[A:] = y_priority

        y_power = np.zeros((num_nodes,), dtype=np.float32)
        y_power[A:] = p_i.astype(np.float32)

        scheduled_mask = torch.zeros(num_nodes, dtype=torch.bool)
        scheduled_mask[A:] = torch.tensor(
            (S_i.sum(axis=1) > 0),
            dtype=torch.bool,
        )

        graph = Data(
            x=torch.tensor(x, dtype=torch.float32),
            edge_index=edge_index,
            edge_weight=edge_weight,
            y_priority=torch.tensor(y_pri, dtype=torch.float32),
            y_power=torch.tensor(y_power, dtype=torch.float32),
            scheduled_mask=scheduled_mask,
            train_mask=train_mask,
        )

        graph.drop_id = torch.tensor([i], dtype=torch.long)

        dataset.append(graph)

    return dataset


def split_dataset_iid(dataset, num_clients: int, seed: int = 1234):
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")

    idx = np.arange(len(dataset))
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)

    splits = np.array_split(idx, num_clients)

    return [[dataset[int(i)] for i in s] for s in splits]


def split_dataset_noniid_by_beta(dataset, num_clients: int, seed: int = 1234):
    """
    Non-IID by beta / edge weight.

    使用每張 graph 的平均 edge_weight 當作通道條件分數，
    再由低到高排序切給 clients。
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
    Non-IID by priority.

    每張 graph 使用 UE 平均 priority label 當作分數，
    再由低到高排序切給 clients。
    """
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")

    scores = []

    for i, g in enumerate(dataset):
        if hasattr(g, "y_priority"):
            y_pri = g.y_priority
        else:
            raise RuntimeError(
                "Graph missing y_priority field for priority-based split."
            )

        ue_mask = g.train_mask

        if int(ue_mask.sum().item()) == 0:
            score = 0.0
        else:
            score = float(y_pri[ue_mask].mean().item())

        scores.append((score, i))

    scores.sort(key=lambda x: x[0])
    sorted_idx = [idx for _, idx in scores]

    splits = np.array_split(sorted_idx, num_clients)

    return [[dataset[int(i)] for i in s] for s in splits]


def summarize_client_split(client_datasets):
    print(">>> Client split summary:")

    for cid, ds in enumerate(client_datasets):
        if len(ds) == 0:
            print(f"    Client {cid}: empty")
            continue

        edge_means = [float(g.edge_weight.mean().item()) for g in ds]

        priority_means = []
        sched_ratios = []
        power_means = []

        for g in ds:
            if hasattr(g, "y_priority"):
                priority_means.append(float(g.y_priority[g.train_mask].mean().item()))

            if hasattr(g, "scheduled_mask"):
                sched_ratios.append(
                    float(g.scheduled_mask[g.train_mask].float().mean().item())
                )

            if hasattr(g, "y_power"):
                power_means.append(float(g.y_power[g.train_mask].mean().item()))

        msg = (
            f"    Client {cid}: n={len(ds)} | "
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


def build_clients_from_parts(
    part_files,
    stats_from,
    topL_edges,
    scheduled_bonus,
):
    client_datasets = []
    client_sizes = []

    for i, part_path in enumerate(part_files):
        print(f">>> building client {i}: {part_path}")

        dataset = build_graphs_priority_power_from_labeled_npz(
            npz_path=part_path,
            stats_from=stats_from,
            topL_edges=int(topL_edges),
            scheduled_bonus=float(scheduled_bonus),
        )

        client_datasets.append(dataset)
        client_sizes.append(len(dataset))

        print(f"    samples: {len(dataset)}")

    return client_datasets, client_sizes


def build_clients_by_split_mode(
    part_files,
    stats_from,
    topL_edges,
    scheduled_bonus,
    split_mode,
    num_clients,
    seed,
):
    if split_mode == "parts":
        return build_clients_from_parts(
            part_files=part_files,
            stats_from=stats_from,
            topL_edges=topL_edges,
            scheduled_bonus=scheduled_bonus,
        )

    print(">>> Loading all trajectory part files into one dataset for client re-splitting...")

    all_dataset = []

    for i, part_path in enumerate(part_files):
        print(f">>> loading part {i}: {part_path}")

        ds = build_graphs_priority_power_from_labeled_npz(
            npz_path=part_path,
            stats_from=stats_from,
            topL_edges=int(topL_edges),
            scheduled_bonus=float(scheduled_bonus),
        )

        all_dataset.extend(ds)

    print(f">>> total flattened trajectory graphs: {len(all_dataset)}")

    if len(all_dataset) < int(num_clients):
        raise ValueError(
            f"Dataset too small ({len(all_dataset)}) for num_clients={num_clients}"
        )

    if split_mode == "iid":
        client_datasets = split_dataset_iid(
            all_dataset,
            num_clients=int(num_clients),
            seed=int(seed),
        )

    elif split_mode == "noniid_beta":
        client_datasets = split_dataset_noniid_by_beta(
            all_dataset,
            num_clients=int(num_clients),
            seed=int(seed),
        )

    elif split_mode == "noniid_priority":
        client_datasets = split_dataset_noniid_by_priority(
            all_dataset,
            num_clients=int(num_clients),
            seed=int(seed),
        )

    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")

    client_sizes = [len(ds) for ds in client_datasets]

    return client_datasets, client_sizes


def build_base_power_from_mask(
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
    if pred.numel() <= 1:
        return torch.tensor(0.0, device=pred.device)

    pred_var = torch.var(pred, unbiased=False)
    tgt_var = torch.var(target, unbiased=False)

    return (pred_var - tgt_var) ** 2


def compute_shared_losses(
    pred_priority: torch.Tensor,
    pred_power: torch.Tensor,
    batch,
    lambda_priority: float,
    lambda_power: float,
    lambda_idle_zero: float,
    lambda_sum: float,
    lambda_var: float,
):
    ue_mask = batch.train_mask
    sched_mask = ue_mask & batch.scheduled_mask
    idle_mask = ue_mask & (~batch.scheduled_mask)

    pred_pri_u = pred_priority[ue_mask]

    y_pri_u = batch.y_priority[ue_mask]

    loss_priority = F.smooth_l1_loss(pred_pri_u, y_pri_u)

    if int(sched_mask.sum().item()) > 0:
        pred_sched = pred_power[sched_mask]
        true_sched = batch.y_power[sched_mask]

        loss_power = F.smooth_l1_loss(pred_sched, true_sched)
        loss_sum = (torch.sum(pred_sched) - torch.sum(true_sched)) ** 2
        loss_var = variance_match_loss(pred_sched, true_sched)

    else:
        loss_power = torch.zeros((), device=pred_power.device)
        loss_sum = torch.zeros((), device=pred_power.device)
        loss_var = torch.zeros((), device=pred_power.device)

    if int(idle_mask.sum().item()) > 0:
        loss_idle_zero = torch.mean(pred_power[idle_mask] ** 2)
    else:
        loss_idle_zero = torch.zeros((), device=pred_power.device)

    total = (
        float(lambda_priority) * loss_priority
        + float(lambda_power) * loss_power
        + float(lambda_idle_zero) * loss_idle_zero
        + float(lambda_sum) * loss_sum
        + float(lambda_var) * loss_var
    )

    metrics = {
        "total": total,
        "priority": loss_priority.detach(),
        "power": loss_power.detach(),
        "idle_zero": loss_idle_zero.detach(),
        "sum": loss_sum.detach(),
        "var": loss_var.detach(),
        "power_mae_sched": torch.zeros((), device=pred_power.device),
        "power_rmse_sched": torch.zeros((), device=pred_power.device),
    }

    if int(sched_mask.sum().item()) > 0:
        diff = pred_power[sched_mask].detach() - batch.y_power[sched_mask].detach()
        metrics["power_mae_sched"] = torch.mean(torch.abs(diff))
        metrics["power_rmse_sched"] = torch.sqrt(torch.mean(diff ** 2))

    return total, metrics


def train_one_local_epoch(
    model,
    loader,
    optimizer,
    device,
    pmax: float,
    base_power_mode: str,
    base_power_value: float,
    lambda_priority: float,
    lambda_power: float,
    lambda_idle_zero: float,
    lambda_sum: float,
    lambda_var: float,
    power_scale: float,
):
    model.train()

    total_loss_weighted = 0.0
    total_count = 0

    metric_sums = {
        "priority": 0.0,
        "power": 0.0,
        "idle_zero": 0.0,
        "sum": 0.0,
        "var": 0.0,
        "power_mae_sched": 0.0,
        "power_rmse_sched": 0.0,
    }

    n_batches = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        base_power = build_base_power_from_mask(
            num_nodes=int(batch.x.shape[0]),
            ue_mask=batch.train_mask,
            pmax=float(pmax),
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

        pred_priority = pred_priority.squeeze(-1) if pred_priority.ndim > 1 else pred_priority
        pred_power = pred_power.squeeze(-1) if pred_power.ndim > 1 else pred_power

        loss, metrics = compute_shared_losses(
            pred_priority=pred_priority,
            pred_power=pred_power,
            batch=batch,
            lambda_priority=float(lambda_priority),
            lambda_power=power_scale * float(lambda_power),
            lambda_idle_zero=power_scale * float(lambda_idle_zero),
            lambda_sum=power_scale * float(lambda_sum),
            lambda_var=power_scale * float(lambda_var),
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Local training loss became NaN/Inf.")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        n = int(batch.train_mask.sum().item())
        total_loss_weighted += float(loss.item()) * n
        total_count += n

        for k in metric_sums.keys():
            metric_sums[k] += float(metrics[k].item())

        n_batches += 1

    nb = max(n_batches, 1)

    avg_metrics = {k: v / nb for k, v in metric_sums.items()}
    avg_metrics["loss"] = total_loss_weighted / max(total_count, 1)

    return avg_metrics


@torch.no_grad()
def evaluate_global_model(
    model,
    client_loaders,
    device,
    pmax: float,
    base_power_mode: str,
    base_power_value: float,
    lambda_priority: float,
    lambda_power: float,
    lambda_idle_zero: float,
    lambda_sum: float,
    lambda_var: float,
):
    model.eval()

    total_loss_weighted = 0.0
    total_count = 0

    metric_sums = {
        "priority": 0.0,
        "power": 0.0,
        "idle_zero": 0.0,
        "sum": 0.0,
        "var": 0.0,
        "power_mae_sched": 0.0,
        "power_rmse_sched": 0.0,
    }

    n_batches = 0

    for loader in client_loaders:
        for batch in loader:
            batch = batch.to(device)

            base_power = build_base_power_from_mask(
                num_nodes=int(batch.x.shape[0]),
                ue_mask=batch.train_mask,
                pmax=float(pmax),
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

            pred_priority = pred_priority.squeeze(-1) if pred_priority.ndim > 1 else pred_priority
            pred_power = pred_power.squeeze(-1) if pred_power.ndim > 1 else pred_power

            loss, metrics = compute_shared_losses(
                pred_priority=pred_priority,
                pred_power=pred_power,
                batch=batch,
                lambda_priority=float(lambda_priority),
                lambda_power=float(lambda_power),
                lambda_idle_zero=float(lambda_idle_zero),
                lambda_sum=float(lambda_sum),
                lambda_var=float(lambda_var),
            )

            n = int(batch.train_mask.sum().item())
            total_loss_weighted += float(loss.item()) * n
            total_count += n

            for k in metric_sums.keys():
                metric_sums[k] += float(metrics[k].item())

            n_batches += 1

    nb = max(n_batches, 1)

    avg_metrics = {k: v / nb for k, v in metric_sums.items()}
    avg_metrics["loss"] = total_loss_weighted / max(total_count, 1)

    return avg_metrics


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

    ap.add_argument("--train_prefix", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--stats_from", type=str, required=True)
    ap.add_argument("--history_csv", type=str, default=None)

    ap.add_argument("--topL_edges", type=int, default=8)
    ap.add_argument("--scheduled_bonus", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--pmax", type=float, default=0.1)

    ap.add_argument(
        "--split_mode",
        type=str,
        default="parts",
        choices=["parts", "iid", "noniid_beta", "noniid_priority"],
        help=(
            "parts: original behavior, each .part*.npz is one client; "
            "iid: merge all parts then IID split; "
            "noniid_beta: merge all parts then split by average edge weight; "
            "noniid_priority: merge all parts then split by average UE priority label."
        ),
    )

    ap.add_argument("--num_clients", type=int, default=5)

    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--clients_per_round", type=int, default=5)
    ap.add_argument("--local_epochs", type=int, default=1)

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)

    ap.add_argument(
        "--base_power_mode",
        type=str,
        default="half",
        choices=["half", "full", "const"],
    )
    ap.add_argument("--base_power_value", type=float, default=0.5)
    ap.add_argument("--residual_scale", type=float, default=0.35)
    ap.add_argument("--power_warmup_rounds", type=int, default=5)

    ap.add_argument("--lambda_priority", type=float, default=1.0)
    ap.add_argument("--lambda_power", type=float, default=3.0)
    ap.add_argument("--lambda_idle_zero", type=float, default=1.0)
    ap.add_argument("--lambda_sum", type=float, default=0.2)
    ap.add_argument("--lambda_var", type=float, default=1.0)

    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")

    ap.add_argument("--save_every_round", action="store_true")

    args = ap.parse_args()
    set_seed(args.seed)

    device = torch.device(
        "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    print(f">>> device: {device}")

    part_files = resolve_part_files(args.train_prefix)
    print(f">>> found {len(part_files)} trajectory part files")

    client_datasets, client_sizes = build_clients_by_split_mode(
        part_files=part_files,
        stats_from=args.stats_from,
        topL_edges=int(args.topL_edges),
        scheduled_bonus=float(args.scheduled_bonus),
        split_mode=args.split_mode,
        num_clients=int(args.num_clients),
        seed=int(args.seed),
    )

    summarize_client_split(client_datasets)

    client_loaders = [
        DataLoader(ds, batch_size=int(args.batch_size), shuffle=True)
        for ds in client_datasets
    ]

    global_model = PriorityPowerGNN(
        in_channels=5,
        hidden_channels=int(args.hidden),
        pmax=float(args.pmax),
        residual_scale=float(args.residual_scale),
    ).to(device)

    best_state = copy.deepcopy(global_model.state_dict())
    best_metric = float("inf")

    num_clients = len(client_datasets)
    cpr = min(int(args.clients_per_round), num_clients)

    history = []

    print(
        f">>> FL traj shared config | split_mode={args.split_mode}, "
        f"num_clients={num_clients}, rounds={args.rounds}, "
        f"clients_per_round={cpr}, local_epochs={args.local_epochs}, "
        f"batch_size={args.batch_size}"
    )

    print(
        f">>> loss weights | priority={args.lambda_priority}, "
        f"power={args.lambda_power}, idle_zero={args.lambda_idle_zero}, "
        f"sum={args.lambda_sum}, var={args.lambda_var}"
    )

    print(
        f">>> power config | pmax={args.pmax}, "
        f"base_power_mode={args.base_power_mode}, "
        f"base_power_value={args.base_power_value}, "
        f"residual_scale={args.residual_scale}, "
        f"power_warmup_rounds={args.power_warmup_rounds}"
    )

    print(f">>> client sizes: {client_sizes}")

    for rnd in range(int(args.rounds)):
        power_scale = 1.0 if rnd >= int(args.power_warmup_rounds) else 0.2

        sampled = np.random.choice(num_clients, size=cpr, replace=False).tolist()

        local_states = []
        local_weights = []
        local_losses = []
        local_priority_losses = []
        local_power_losses = []
        local_idle_zero_losses = []
        local_sum_losses = []
        local_var_losses = []
        local_power_maes = []
        local_power_rmses = []

        for cid in sampled:
            local_model = PriorityPowerGNN(
                in_channels=5,
                hidden_channels=int(args.hidden),
                pmax=float(args.pmax),
                residual_scale=float(args.residual_scale),
            ).to(device)

            local_model.load_state_dict(copy.deepcopy(global_model.state_dict()))

            optimizer = torch.optim.Adam(
                local_model.parameters(),
                lr=float(args.lr),
                weight_decay=float(args.weight_decay),
            )

            last_metrics = None

            for _ in range(int(args.local_epochs)):
                last_metrics = train_one_local_epoch(
                    model=local_model,
                    loader=client_loaders[cid],
                    optimizer=optimizer,
                    device=device,
                    pmax=float(args.pmax),
                    base_power_mode=args.base_power_mode,
                    base_power_value=float(args.base_power_value),
                    lambda_priority=float(args.lambda_priority),
                    lambda_power=float(args.lambda_power),
                    lambda_idle_zero=float(args.lambda_idle_zero),
                    lambda_sum=float(args.lambda_sum),
                    lambda_var=float(args.lambda_var),
                    power_scale=float(power_scale),
                )

            local_states.append(copy.deepcopy(local_model.state_dict()))
            local_weights.append(float(client_sizes[cid]))
            local_losses.append(float(last_metrics["loss"]))
            local_priority_losses.append(float(last_metrics["priority"]))
            local_power_losses.append(float(last_metrics["power"]))
            local_idle_zero_losses.append(float(last_metrics["idle_zero"]))
            local_sum_losses.append(float(last_metrics["sum"]))
            local_var_losses.append(float(last_metrics["var"]))
            local_power_maes.append(float(last_metrics["power_mae_sched"]))
            local_power_rmses.append(float(last_metrics["power_rmse_sched"]))

            print(
                f"[Round {rnd + 1:02d}/{args.rounds}] "
                f"Client {cid}: "
                f"loss={last_metrics['loss']:.6f} | "
                f"pri={last_metrics['priority']:.6f} | "
                f"pwr={last_metrics['power']:.6f} | "
                f"idle0={last_metrics['idle_zero']:.6f} | "
                f"sum={last_metrics['sum']:.6f} | "
                f"var={last_metrics['var']:.6f} | "
                f"p_mae={last_metrics['power_mae_sched']:.6f} | "
                f"p_rmse={last_metrics['power_rmse_sched']:.6f}"
            )

        new_global_state = fedavg(local_states, local_weights)
        global_model.load_state_dict(new_global_state)

        global_metrics = evaluate_global_model(
            model=global_model,
            client_loaders=client_loaders,
            device=device,
            pmax=float(args.pmax),
            base_power_mode=args.base_power_mode,
            base_power_value=float(args.base_power_value),
            lambda_priority=float(args.lambda_priority),
            lambda_power=float(args.lambda_power),
            lambda_idle_zero=float(args.lambda_idle_zero),
            lambda_sum=float(args.lambda_sum),
            lambda_var=float(args.lambda_var),
        )

        avg_local_loss = float(np.mean(local_losses))
        avg_local_priority = float(np.mean(local_priority_losses))
        avg_local_power = float(np.mean(local_power_losses))
        avg_local_idle_zero = float(np.mean(local_idle_zero_losses))
        avg_local_sum = float(np.mean(local_sum_losses))
        avg_local_var = float(np.mean(local_var_losses))
        avg_local_p_mae = float(np.mean(local_power_maes))
        avg_local_p_rmse = float(np.mean(local_power_rmses))

        history.append(
            {
                "round": rnd + 1,
                "power_scale": power_scale,
                "sampled_clients": str(sampled),
                "avg_local_loss": avg_local_loss,
                "avg_local_priority_loss": avg_local_priority,
                "avg_local_power_loss": avg_local_power,
                "avg_local_idle_zero_loss": avg_local_idle_zero,
                "avg_local_sum_loss": avg_local_sum,
                "avg_local_var_loss": avg_local_var,
                "avg_local_power_mae_sched": avg_local_p_mae,
                "avg_local_power_rmse_sched": avg_local_p_rmse,
                "global_loss": global_metrics["loss"],
                "global_priority_loss": global_metrics["priority"],
                "global_power_loss": global_metrics["power"],
                "global_idle_zero_loss": global_metrics["idle_zero"],
                "global_sum_loss": global_metrics["sum"],
                "global_var_loss": global_metrics["var"],
                "global_power_mae_sched": global_metrics["power_mae_sched"],
                "global_power_rmse_sched": global_metrics["power_rmse_sched"],
            }
        )

        print(
            f"[Round {rnd + 1:02d}/{args.rounds}] "
            f"power_scale={power_scale:.2f} | "
            f"sampled_clients={sampled} | "
            f"avg_local_loss={avg_local_loss:.6f} || "
            f"global_loss={global_metrics['loss']:.6f} | "
            f"global_pri={global_metrics['priority']:.6f} | "
            f"global_pwr={global_metrics['power']:.6f} | "
            f"global_idle0={global_metrics['idle_zero']:.6f} | "
            f"global_sum={global_metrics['sum']:.6f} | "
            f"global_var={global_metrics['var']:.6f} | "
            f"global_p_mae={global_metrics['power_mae_sched']:.6f} | "
            f"global_p_rmse={global_metrics['power_rmse_sched']:.6f}"
        )

        if global_metrics["loss"] < best_metric:
            best_metric = global_metrics["loss"]
            best_state = copy.deepcopy(global_model.state_dict())

        if args.save_every_round:
            round_path = args.out.replace(".pth", f".round{rnd + 1:02d}.pth")
            torch.save(global_model.state_dict(), round_path)

    global_model.load_state_dict(best_state)

    out_dir = os.path.dirname(args.out)

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    torch.save(global_model.state_dict(), args.out)

    save_history_csv(history, args.history_csv)

    print(f">>> Saved best FL traj shared priority+power model to: {args.out}")
    print(f">>> Best global_train_loss: {best_metric:.6f}")


if __name__ == "__main__":
    main()