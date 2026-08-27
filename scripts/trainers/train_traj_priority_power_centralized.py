# train_traj_priority_power_centralized.py
"""
集中式 Trajectory Priority-Power GNN 訓練程式。

此版本會合併所有 trajectory part 檔案，依「完整軌跡序列」切分訓練集與驗證集，
避免同一條軌跡的不同時間點同時出現在訓練與驗證資料中。程式保留原始圖建構、
Priority/Power 多任務損失及 Power Warmup，並移除 client、本地更新與 FedAvg。
"""

import argparse
import copy
import csv
import glob
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from src.models.priority_power_gnn import PriorityPowerGNN


def set_seed(seed: int = 1234) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device_arg)


def save_history_csv(history: list[dict], path: str | None) -> None:
    if path is None:
        return

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not history:
        print(f"[WARN] history is empty, skip saving: {path}")
        return

    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    print(f">>> Saved centralized trajectory history to: {out_path}")


def resolve_part_files(prefix_or_glob: str) -> list[str]:
    if any(ch in prefix_or_glob for ch in "*?["):
        files = sorted(glob.glob(prefix_or_glob))
    else:
        files = sorted(glob.glob(prefix_or_glob + ".part*.npz"))

    if not files:
        raise FileNotFoundError(
            f"No trajectory part files found for: {prefix_or_glob}"
        )
    return files


def load_npz_stats(npz_path: str) -> tuple[float, float]:
    data = np.load(npz_path)

    if "beta_mu_db" in data.files and "beta_sigma_db" in data.files:
        mu = float(data["beta_mu_db"])
        sigma = float(data["beta_sigma_db"])
    else:
        beta = data["beta"].astype(np.float32)
        beta_db = 10.0 * np.log10(beta + 1e-12)
        mu = float(np.mean(beta_db))
        sigma = float(np.std(beta_db))

    return mu, max(sigma, 1e-6)


def normalize_01(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = x.astype(np.float32)
    x_min = float(np.min(x))
    x_max = float(np.max(x))

    if x_max - x_min < eps:
        return np.zeros_like(x, dtype=np.float32)

    return ((x - x_min) / (x_max - x_min + eps)).astype(np.float32)


def flatten_sample_array(arr: np.ndarray, sample_tail_dims: int) -> np.ndarray:
    if arr.ndim < sample_tail_dims:
        raise ValueError(
            f"Array ndim={arr.ndim} smaller than sample_tail_dims={sample_tail_dims}; "
            f"shape={arr.shape}"
        )

    if arr.ndim == sample_tail_dims:
        return arr.reshape((1,) + arr.shape)

    leading = int(np.prod(arr.shape[:-sample_tail_dims]))
    return arr.reshape((leading,) + arr.shape[-sample_tail_dims:])


def flatten_positions(
    beta: np.ndarray,
    ue_pos: np.ndarray,
    ap_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if beta.ndim == 2:
        if ue_pos.ndim != 2 or ap_pos.ndim != 2:
            raise ValueError(
                f"For beta.ndim=2, expected 2D positions; "
                f"ue_pos={ue_pos.shape}, ap_pos={ap_pos.shape}"
            )
        return ue_pos[None, ...], ap_pos[None, ...]

    if beta.ndim == 3:
        if ue_pos.ndim != 3 or ap_pos.ndim != 3:
            raise ValueError(
                f"For beta.ndim=3, expected 3D positions; "
                f"ue_pos={ue_pos.shape}, ap_pos={ap_pos.shape}"
            )
        return ue_pos, ap_pos

    if beta.ndim != 4:
        raise ValueError(f"Unsupported beta shape for positions: {beta.shape}")

    n_drop, n_time, n_ap, n_ue = beta.shape

    if ue_pos.ndim == 4:
        if ue_pos.shape[:2] != (n_drop, n_time):
            raise ValueError(
                f"ue_pos shape mismatch: beta={beta.shape}, ue_pos={ue_pos.shape}"
            )
        ue_pos_flat = ue_pos.reshape(n_drop * n_time, n_ue, 3)
    elif ue_pos.ndim == 3:
        if ue_pos.shape[0] != n_drop:
            raise ValueError(
                f"ue_pos broadcast mismatch: beta={beta.shape}, ue_pos={ue_pos.shape}"
            )
        ue_pos_flat = np.repeat(ue_pos[:, None, :, :], n_time, axis=1).reshape(
            n_drop * n_time, n_ue, 3
        )
    else:
        raise ValueError(f"Unsupported ue_pos shape: {ue_pos.shape}")

    if ap_pos.ndim == 4:
        if ap_pos.shape[:2] != (n_drop, n_time):
            raise ValueError(
                f"ap_pos shape mismatch: beta={beta.shape}, ap_pos={ap_pos.shape}"
            )
        ap_pos_flat = ap_pos.reshape(n_drop * n_time, n_ap, 3)
    elif ap_pos.ndim == 3:
        if ap_pos.shape[0] != n_drop:
            raise ValueError(
                f"ap_pos broadcast mismatch: beta={beta.shape}, ap_pos={ap_pos.shape}"
            )
        ap_pos_flat = np.repeat(ap_pos[:, None, :, :], n_time, axis=1).reshape(
            n_drop * n_time, n_ap, 3
        )
    else:
        raise ValueError(f"Unsupported ap_pos shape: {ap_pos.shape}")

    return ue_pos_flat, ap_pos_flat


def sequence_and_time_ids(
    beta: np.ndarray,
    sequence_offset: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    為每個攤平後的時間點建立 sequence_id 與 time_id。

    beta=[N,T,A,U] 時，同一個 N 的全部 T 個時間點共用 sequence_id；
    beta=[N,A,U] 時，每筆樣本視為獨立序列。
    """
    if beta.ndim == 4:
        n_drop, n_time = int(beta.shape[0]), int(beta.shape[1])
        seq_ids = np.repeat(
            np.arange(sequence_offset, sequence_offset + n_drop), n_time
        )
        time_ids = np.tile(np.arange(n_time), n_drop)
        return seq_ids, time_ids, n_drop

    if beta.ndim == 3:
        n_sample = int(beta.shape[0])
        seq_ids = np.arange(sequence_offset, sequence_offset + n_sample)
        time_ids = np.zeros(n_sample, dtype=np.int64)
        return seq_ids, time_ids, n_sample

    if beta.ndim == 2:
        return (
            np.asarray([sequence_offset], dtype=np.int64),
            np.asarray([0], dtype=np.int64),
            1,
        )

    raise ValueError(f"Unsupported beta shape: {beta.shape}")


def build_priority_target(
    beta: np.ndarray,
    ap_cluster: np.ndarray,
    schedule: np.ndarray,
    scheduled_bonus: float,
) -> np.ndarray:
    n_ue, _ = ap_cluster.shape
    cluster_gain = np.zeros((n_ue,), dtype=np.float32)

    for u in range(n_ue):
        cluster_gain[u] = float(np.sum(ap_cluster[u] * beta[:, u]))

    gain_norm = normalize_01(cluster_gain)
    is_scheduled = (schedule.sum(axis=1) > 0).astype(np.float32)
    return (
        gain_norm + float(scheduled_bonus) * is_scheduled
    ).astype(np.float32)


def build_graphs_from_labeled_npz(
    npz_path: str,
    stats_from: str,
    topL_edges: int = 8,
    scheduled_bonus: float = 1.0,
    sequence_offset: int = 0,
    sample_offset: int = 0,
) -> tuple[list[Data], int, int]:
    data = np.load(npz_path)
    required = ["beta", "pilot", "ue_pos", "ap_pos", "A", "S", "p"]

    for key in required:
        if key not in data.files:
            raise KeyError(f"{npz_path} missing required field: {key}")

    beta = data["beta"]
    pilot = data["pilot"]
    ue_pos = data["ue_pos"]
    ap_pos = data["ap_pos"]
    ap_cluster_all = data["A"]
    schedule_all = data["S"]
    power_all = data["p"]

    mu, sigma = load_npz_stats(stats_from)

    beta_flat = flatten_sample_array(beta, 2)
    pilot_flat = flatten_sample_array(pilot, 1)
    cluster_flat = flatten_sample_array(ap_cluster_all, 2)
    schedule_flat = flatten_sample_array(schedule_all, 2)
    power_flat = flatten_sample_array(power_all, 1)
    ue_pos_flat, ap_pos_flat = flatten_positions(beta, ue_pos, ap_pos)

    seq_ids, time_ids, n_sequences = sequence_and_time_ids(
        beta=beta,
        sequence_offset=sequence_offset,
    )

    n_sample, n_ap, n_ue = beta_flat.shape
    if len(seq_ids) != n_sample:
        raise RuntimeError(
            f"Sequence ID count mismatch: ids={len(seq_ids)}, samples={n_sample}"
        )

    tau_p = int(np.max(pilot_flat) + 1) if pilot_flat.size > 0 else 1
    tau_p = max(tau_p, 1)
    topL_edges = max(1, min(int(topL_edges), n_ap))

    dataset: list[Data] = []

    for i in range(n_sample):
        beta_i = beta_flat[i]
        pilot_i = pilot_flat[i]
        ue_pos_i = ue_pos_flat[i]
        ap_pos_i = ap_pos_flat[i]
        cluster_i = cluster_flat[i]
        schedule_i = schedule_flat[i]
        power_i = power_flat[i]

        num_nodes = n_ap + n_ue
        x = np.zeros((num_nodes, 5), dtype=np.float32)

        x[:n_ap, 0] = 0.0
        x[:n_ap, 1:4] = ap_pos_i / 1000.0
        x[:n_ap, 4] = 0.0

        x[n_ap:, 0] = 1.0
        x[n_ap:, 1:4] = ue_pos_i / 1000.0
        x[n_ap:, 4] = (
            pilot_i.astype(np.float32) / max(tau_p - 1, 1)
        ).astype(np.float32)

        beta_db = 10.0 * np.log10(beta_i + 1e-12)
        z = (beta_db - mu) / max(float(sigma), 1e-6)
        beta_weight = 1.0 / (1.0 + np.exp(-z))
        beta_weight = np.clip(beta_weight, 1e-4, 1.0).astype(np.float32)

        edge_indices: list[list[int]] = []
        edge_weights: list[float] = []

        for u in range(n_ue):
            ap_idx = np.argsort(-beta_i[:, u])[:topL_edges]
            ue_idx = n_ap + u

            for a in ap_idx:
                weight = float(beta_weight[a, u])
                edge_indices.append([int(a), int(ue_idx)])
                edge_indices.append([int(ue_idx), int(a)])
                edge_weights.extend([weight, weight])

        if not edge_indices:
            raise RuntimeError(
                f"Graph {i} has zero edges. Check topL_edges or beta."
            )

        edge_index = torch.tensor(
            edge_indices, dtype=torch.long
        ).t().contiguous()
        edge_weight = torch.tensor(edge_weights, dtype=torch.float32)

        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[n_ap:] = True

        y_priority_ue = build_priority_target(
            beta=beta_i,
            ap_cluster=cluster_i,
            schedule=schedule_i,
            scheduled_bonus=scheduled_bonus,
        )
        y_priority = np.zeros((num_nodes,), dtype=np.float32)
        y_priority[n_ap:] = y_priority_ue

        y_power = np.zeros((num_nodes,), dtype=np.float32)
        y_power[n_ap:] = power_i.astype(np.float32)

        scheduled_mask = torch.zeros(num_nodes, dtype=torch.bool)
        scheduled_mask[n_ap:] = torch.tensor(
            schedule_i.sum(axis=1) > 0,
            dtype=torch.bool,
        )

        graph = Data(
            x=torch.tensor(x, dtype=torch.float32),
            edge_index=edge_index,
            edge_weight=edge_weight,
            y_priority=torch.tensor(y_priority, dtype=torch.float32),
            y_power=torch.tensor(y_power, dtype=torch.float32),
            scheduled_mask=scheduled_mask,
            train_mask=train_mask,
        )
        graph.drop_id = torch.tensor([sample_offset + i], dtype=torch.long)
        graph.sequence_id = torch.tensor([int(seq_ids[i])], dtype=torch.long)
        graph.time_id = torch.tensor([int(time_ids[i])], dtype=torch.long)
        dataset.append(graph)

    return (
        dataset,
        sequence_offset + n_sequences,
        sample_offset + n_sample,
    )


def load_all_trajectory_graphs(
    part_files: list[str],
    stats_from: str,
    topL_edges: int,
    scheduled_bonus: float,
) -> list[Data]:
    dataset: list[Data] = []
    sequence_offset = 0
    sample_offset = 0

    for part_index, part_path in enumerate(part_files):
        print(f">>> loading trajectory part {part_index}: {part_path}")
        graphs, sequence_offset, sample_offset = build_graphs_from_labeled_npz(
            npz_path=part_path,
            stats_from=stats_from,
            topL_edges=int(topL_edges),
            scheduled_bonus=float(scheduled_bonus),
            sequence_offset=sequence_offset,
            sample_offset=sample_offset,
        )
        dataset.extend(graphs)
        print(
            f"    graphs={len(graphs)}, cumulative_graphs={len(dataset)}, "
            f"cumulative_sequences={sequence_offset}"
        )

    return dataset


def split_by_sequence(
    dataset: list[Data],
    val_ratio: float,
    seed: int,
) -> tuple[list[Data], list[Data], set[int], set[int]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1.")
    if len(dataset) < 2:
        raise ValueError("Dataset too small for train/validation split.")

    sequence_ids = sorted(
        {int(graph.sequence_id.item()) for graph in dataset}
    )
    if len(sequence_ids) < 2:
        raise ValueError(
            "At least two independent trajectory sequences are required "
            "for leakage-free train/validation splitting."
        )

    rng = np.random.default_rng(seed)
    shuffled = np.asarray(sequence_ids, dtype=np.int64)
    rng.shuffle(shuffled)

    n_val = max(1, int(round(float(val_ratio) * len(shuffled))))
    n_val = min(n_val, len(shuffled) - 1)

    val_sequences = {int(v) for v in shuffled[:n_val]}
    train_sequences = {int(v) for v in shuffled[n_val:]}

    train_set = [
        graph
        for graph in dataset
        if int(graph.sequence_id.item()) in train_sequences
    ]
    val_set = [
        graph
        for graph in dataset
        if int(graph.sequence_id.item()) in val_sequences
    ]

    if not train_set or not val_set:
        raise RuntimeError("Sequence split produced an empty train or validation set.")

    return train_set, val_set, train_sequences, val_sequences


def build_base_power(
    num_nodes: int,
    ue_mask: torch.Tensor,
    pmax: float,
    mode: str = "half",
    const_ratio: float = 0.5,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    base = torch.zeros((num_nodes,), dtype=torch.float32, device=device)

    if mode == "half":
        value = 0.5 * float(pmax)
    elif mode == "full":
        value = float(pmax)
    elif mode == "const":
        if not 0.0 <= const_ratio <= 1.0:
            raise ValueError("base_power_value must be within [0, 1].")
        value = float(const_ratio) * float(pmax)
    else:
        raise ValueError("base_power_mode must be one of: half, full, const")

    base[ue_mask] = value
    return base


def variance_match_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.numel() <= 1:
        return torch.zeros((), device=pred.device)
    return (
        torch.var(pred, unbiased=False) - torch.var(target, unbiased=False)
    ) ** 2


def squeeze_scalar_head(output: torch.Tensor) -> torch.Tensor:
    if output.ndim > 1 and output.shape[-1] == 1:
        return output.squeeze(-1)
    return output


def compute_rank_corr(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred_np = pred.detach().cpu().numpy().astype(np.float64).reshape(-1)
    target_np = target.detach().cpu().numpy().astype(np.float64).reshape(-1)

    if pred_np.size < 2:
        return 0.0

    pred_std = float(np.std(pred_np))
    target_std = float(np.std(target_np))
    if pred_std < 1e-12 or target_std < 1e-12:
        return 0.0

    return float(np.corrcoef(pred_np, target_np)[0, 1])


def compute_multitask_loss(
    pred_priority: torch.Tensor,
    pred_power: torch.Tensor,
    batch,
    lambda_priority: float,
    lambda_power: float,
    lambda_idle_zero: float,
    lambda_sum: float,
    lambda_var: float,
    power_scale: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    ue_mask = batch.train_mask
    sched_mask = ue_mask & batch.scheduled_mask
    idle_mask = ue_mask & (~batch.scheduled_mask)

    pred_priority = squeeze_scalar_head(pred_priority)
    pred_power = squeeze_scalar_head(pred_power)

    pred_pri_ue = pred_priority[ue_mask]
    true_pri_ue = batch.y_priority[ue_mask]
    loss_priority = F.smooth_l1_loss(pred_pri_ue, true_pri_ue)

    if int(sched_mask.sum().item()) > 0:
        pred_sched = pred_power[sched_mask]
        true_sched = batch.y_power[sched_mask]
        loss_power = F.smooth_l1_loss(pred_sched, true_sched)
        loss_sum = (torch.sum(pred_sched) - torch.sum(true_sched)) ** 2
        loss_var = variance_match_loss(pred_sched, true_sched)

        diff = pred_sched.detach() - true_sched.detach()
        power_mae_sched = torch.mean(torch.abs(diff))
        power_rmse_sched = torch.sqrt(torch.mean(diff ** 2))
    else:
        zero = torch.zeros((), device=pred_power.device)
        loss_power = zero
        loss_sum = zero
        loss_var = zero
        power_mae_sched = zero
        power_rmse_sched = zero

    if int(idle_mask.sum().item()) > 0:
        loss_idle_zero = torch.mean(pred_power[idle_mask] ** 2)
    else:
        loss_idle_zero = torch.zeros((), device=pred_power.device)

    total = (
        float(lambda_priority) * loss_priority
        + float(power_scale) * float(lambda_power) * loss_power
        + float(power_scale) * float(lambda_idle_zero) * loss_idle_zero
        + float(power_scale) * float(lambda_sum) * loss_sum
        + float(power_scale) * float(lambda_var) * loss_var
    )

    corr = compute_rank_corr(pred_pri_ue, true_pri_ue)
    metrics = {
        "loss": total.detach(),
        "priority_loss": loss_priority.detach(),
        "power_loss": loss_power.detach(),
        "idle_zero_loss": loss_idle_zero.detach(),
        "sum_loss": loss_sum.detach(),
        "var_loss": loss_var.detach(),
        "priority_corr": torch.tensor(
            corr, dtype=torch.float32, device=pred_power.device
        ),
        "power_mae_sched": power_mae_sched,
        "power_rmse_sched": power_rmse_sched,
    }
    return total, metrics


def run_epoch(
    model: PriorityPowerGNN,
    loader: DataLoader,
    device: torch.device,
    pmax: float,
    base_power_mode: str,
    base_power_value: float,
    lambda_priority: float,
    lambda_power: float,
    lambda_idle_zero: float,
    lambda_sum: float,
    lambda_var: float,
    power_scale: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)

    weighted_loss = 0.0
    total_ue = 0
    metric_sums = {
        "priority_loss": 0.0,
        "power_loss": 0.0,
        "idle_zero_loss": 0.0,
        "sum_loss": 0.0,
        "var_loss": 0.0,
        "priority_corr": 0.0,
        "power_mae_sched": 0.0,
        "power_rmse_sched": 0.0,
    }
    n_batches = 0

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for batch in loader:
            batch = batch.to(device)

            if is_training:
                optimizer.zero_grad(set_to_none=True)

            base_power = build_base_power(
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

            loss, metrics = compute_multitask_loss(
                pred_priority=pred_priority,
                pred_power=pred_power,
                batch=batch,
                lambda_priority=lambda_priority,
                lambda_power=lambda_power,
                lambda_idle_zero=lambda_idle_zero,
                lambda_sum=lambda_sum,
                lambda_var=lambda_var,
                power_scale=power_scale,
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Training/evaluation loss became NaN or Inf.")

            if is_training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            n_ue = int(batch.train_mask.sum().item())
            weighted_loss += float(loss.detach().item()) * n_ue
            total_ue += n_ue

            for key in metric_sums:
                metric_sums[key] += float(metrics[key].item())
            n_batches += 1

    if n_batches == 0:
        raise RuntimeError("DataLoader produced zero batches.")

    result = {key: value / n_batches for key, value in metric_sums.items()}
    result["loss"] = weighted_loss / max(total_ue, 1)
    return result


def checkpoint_path(base_path: str, epoch: int) -> Path:
    path = Path(base_path)
    suffix = path.suffix if path.suffix else ".pth"
    return path.with_name(f"{path.stem}.epoch{epoch:03d}{suffix}")


def format_metrics(prefix: str, metrics: dict[str, float]) -> str:
    return (
        f"{prefix}_loss={metrics['loss']:.6f} | "
        f"{prefix}_pri={metrics['priority_loss']:.6f} | "
        f"{prefix}_pwr={metrics['power_loss']:.6f} | "
        f"{prefix}_idle0={metrics['idle_zero_loss']:.6f} | "
        f"{prefix}_sum={metrics['sum_loss']:.6f} | "
        f"{prefix}_var={metrics['var_loss']:.6f} | "
        f"{prefix}_corr={metrics['priority_corr']:.4f} | "
        f"{prefix}_p_mae={metrics['power_mae_sched']:.6f} | "
        f"{prefix}_p_rmse={metrics['power_rmse_sched']:.6f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Centralized Priority-Power GNN training for trajectory data."
    )
    parser.add_argument("--train_prefix", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--stats_from", type=str, required=True)
    parser.add_argument("--history_csv", type=str, default=None)

    parser.add_argument("--topL_edges", type=int, default=8)
    parser.add_argument("--scheduled_bonus", type=float, default=1.0)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--pmax", type=float, default=0.1)

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--device", choices=["auto", "cuda", "cpu"], default="auto"
    )
    parser.add_argument("--num_workers", type=int, default=0)

    parser.add_argument(
        "--base_power_mode",
        type=str,
        default="half",
        choices=["half", "full", "const"],
    )
    parser.add_argument("--base_power_value", type=float, default=0.5)
    parser.add_argument("--residual_scale", type=float, default=0.35)
    parser.add_argument("--power_warmup_epochs", type=int, default=5)

    parser.add_argument("--lambda_priority", type=float, default=1.0)
    parser.add_argument("--lambda_power", type=float, default=3.0)
    parser.add_argument("--lambda_idle_zero", type=float, default=1.0)
    parser.add_argument("--lambda_sum", type=float, default=0.2)
    parser.add_argument("--lambda_var", type=float, default=1.0)
    parser.add_argument("--save_every_epoch", action="store_true")

    args = parser.parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f">>> device: {device}")

    part_files = resolve_part_files(args.train_prefix)
    print(f">>> found {len(part_files)} trajectory part files")

    dataset = load_all_trajectory_graphs(
        part_files=part_files,
        stats_from=args.stats_from,
        topL_edges=int(args.topL_edges),
        scheduled_bonus=float(args.scheduled_bonus),
    )

    train_set, val_set, train_sequences, val_sequences = split_by_sequence(
        dataset=dataset,
        val_ratio=float(args.val_ratio),
        seed=int(args.seed),
    )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(int(args.seed))

    train_loader = DataLoader(
        train_set,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=device.type == "cuda",
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=device.type == "cuda",
    )

    print(
        f">>> centralized sequence split | total_graphs={len(dataset)}, "
        f"train_graphs={len(train_set)}, val_graphs={len(val_set)}"
    )
    print(
        f">>> independent sequences | train={len(train_sequences)}, "
        f"val={len(val_sequences)}"
    )
    print(
        f">>> epochs={args.epochs}, batch_size={args.batch_size}, "
        f"power_warmup_epochs={args.power_warmup_epochs}"
    )

    model = PriorityPowerGNN(
        in_channels=5,
        hidden_channels=int(args.hidden),
        pmax=float(args.pmax),
        residual_scale=float(args.residual_scale),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    history: list[dict] = []

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, int(args.epochs) + 1):
        power_scale = (
            0.2 if epoch <= int(args.power_warmup_epochs) else 1.0
        )

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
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
            optimizer=optimizer,
        )
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            device=device,
            pmax=float(args.pmax),
            base_power_mode=args.base_power_mode,
            base_power_value=float(args.base_power_value),
            lambda_priority=float(args.lambda_priority),
            lambda_power=float(args.lambda_power),
            lambda_idle_zero=float(args.lambda_idle_zero),
            lambda_sum=float(args.lambda_sum),
            lambda_var=float(args.lambda_var),
            power_scale=1.0,
            optimizer=None,
        )

        history.append(
            {
                "epoch": epoch,
                "power_scale": power_scale,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
        )

        print(
            f"[Epoch {epoch:03d}/{args.epochs}] "
            f"power_scale={power_scale:.2f} | "
            f"{format_metrics('train', train_metrics)} || "
            f"{format_metrics('val', val_metrics)}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = float(val_metrics["loss"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if args.save_every_epoch:
            torch.save(model.state_dict(), checkpoint_path(args.out, epoch))

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), args.out)
    save_history_csv(history, args.history_csv)

    print(f">>> Saved best centralized trajectory model to: {args.out}")
    print(f">>> Best epoch: {best_epoch}")
    print(f">>> Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()