# train_priority_power_centralized.py
"""
集中式 Priority-Power GNN 訓練程式。

此版本保留原始圖建構、Priority/Power 多任務損失、Power Warmup 與最佳驗證模型選擇，
並移除 client 資料切分、本地模型更新、FedAvg 與聯邦輪次。
"""

import argparse
import copy
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from src.sim.sim_config import SimConfig
from src.datasets.graph_priority_power import load_and_build_graphs_priority_power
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
    """儲存每個 epoch 的集中式訓練與驗證指標。"""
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

    print(f">>> Saved centralized training history to: {out_path}")


def compute_rank_stats(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> tuple[float, float, float]:
    pred_np = pred.detach().cpu().numpy().astype(np.float64).reshape(-1)
    target_np = target.detach().cpu().numpy().astype(np.float64).reshape(-1)

    mse = float(np.mean((pred_np - target_np) ** 2))
    mae = float(np.mean(np.abs(pred_np - target_np)))

    if pred_np.size < 2:
        corr = 0.0
    else:
        sp = float(np.std(pred_np))
        st = float(np.std(target_np))
        corr = 0.0 if sp < 1e-12 or st < 1e-12 else float(
            np.corrcoef(pred_np, target_np)[0, 1]
        )

    return mse, mae, corr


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
    """抑制功率輸出塌縮為近似常數。"""
    if pred.numel() <= 1:
        return torch.zeros((), device=pred.device)

    pred_var = torch.var(pred, unbiased=False)
    target_var = torch.var(target, unbiased=False)
    return (pred_var - target_var) ** 2


def squeeze_scalar_head(output: torch.Tensor) -> torch.Tensor:
    if output.ndim > 1 and output.shape[-1] == 1:
        return output.squeeze(-1)
    return output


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

    _, _, priority_corr = compute_rank_stats(
        pred_pri_ue.detach(),
        true_pri_ue.detach(),
    )

    metrics = {
        "loss": total.detach(),
        "priority_loss": loss_priority.detach(),
        "power_loss": loss_power.detach(),
        "idle_zero_loss": loss_idle_zero.detach(),
        "sum_loss": loss_sum.detach(),
        "var_loss": loss_var.detach(),
        "priority_corr": torch.tensor(
            priority_corr, dtype=torch.float32, device=pred_power.device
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


def split_train_validation(
    dataset: list,
    val_ratio: float,
    seed: int,
) -> tuple[list, list]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1.")
    if len(dataset) < 2:
        raise ValueError("Dataset too small for train/validation split.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(dataset))

    n_val = max(1, int(round(val_ratio * len(dataset))))
    n_val = min(n_val, len(dataset) - 1)

    val_idx = indices[:n_val]
    train_idx = indices[n_val:]
    return (
        [dataset[int(i)] for i in train_idx],
        [dataset[int(i)] for i in val_idx],
    )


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
        description="Centralized Priority-Power GNN training for static samples."
    )
    parser.add_argument("--npz", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--stats_from", type=str, default=None)
    parser.add_argument("--history_csv", type=str, default=None)

    parser.add_argument("--topL_edges", type=int, default=8)
    parser.add_argument("--scheduled_bonus", type=float, default=1.0)
    parser.add_argument("--hidden", type=int, default=64)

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

    parser.add_argument("--lambda_priority", type=float, default=1.0)
    parser.add_argument("--lambda_power", type=float, default=3.0)
    parser.add_argument("--lambda_idle_zero", type=float, default=1.0)
    parser.add_argument("--lambda_sum", type=float, default=0.2)
    parser.add_argument("--lambda_var", type=float, default=1.0)

    parser.add_argument(
        "--base_power_mode",
        type=str,
        default="half",
        choices=["half", "full", "const"],
    )
    parser.add_argument("--base_power_value", type=float, default=0.5)
    parser.add_argument("--residual_scale", type=float, default=0.35)
    parser.add_argument("--power_warmup_epochs", type=int, default=5)
    parser.add_argument("--save_every_epoch", action="store_true")

    args = parser.parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f">>> device: {device}")

    cfg = SimConfig(seed=args.seed)
    stats_from = args.stats_from if args.stats_from is not None else args.npz

    dataset = load_and_build_graphs_priority_power(
        args.npz,
        topL_edges=int(args.topL_edges),
        stats_from=stats_from,
        scheduled_bonus=float(args.scheduled_bonus),
    )
    train_set, val_set = split_train_validation(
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
        f">>> centralized split | total={len(dataset)}, "
        f"train={len(train_set)}, val={len(val_set)}"
    )
    print(
        f">>> epochs={args.epochs}, batch_size={args.batch_size}, "
        f"power_warmup_epochs={args.power_warmup_epochs}"
    )

    model = PriorityPowerGNN(
        in_channels=5,
        hidden_channels=int(args.hidden),
        pmax=float(cfg.pmax),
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
            pmax=float(cfg.pmax),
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

        # 驗證固定使用完整損失權重，便於跨 epoch 比較及最佳模型選擇。
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            device=device,
            pmax=float(cfg.pmax),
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

    print(f">>> Saved best centralized model to: {args.out}")
    print(f">>> Best epoch: {best_epoch}")
    print(f">>> Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()