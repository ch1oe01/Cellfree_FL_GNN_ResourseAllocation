# train_priority.py
import argparse
import copy
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from src.sim.sim_config import SimConfig
from src.models.priority_gnn import PriorityGNN
from src.datasets.graph_priority import load_and_build_graphs_priority


def set_seed(seed: int = 1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_rank_stats(pred: torch.Tensor, target: torch.Tensor):
    """
    pred   : [N]
    target : [N]

    Returns:
      mse, mae, corr
    """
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


def evaluate(model, loader, device):
    model.eval()

    total_loss_weighted = 0.0
    total_samples = 0

    mse_sum = 0.0
    mae_sum = 0.0
    corr_sum = 0.0
    scheduled_pred_sum = 0.0
    scheduled_true_sum = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            pred = model(batch.x, batch.edge_index, batch.edge_weight).squeeze(-1)  # [num_nodes]

            mask = batch.train_mask
            pred_ue = pred[mask]
            y_ue = batch.y_priority[mask]

            loss = F.smooth_l1_loss(pred_ue, y_ue)

            n = int(mask.sum().item())
            total_loss_weighted += float(loss.item()) * n
            total_samples += n

            mse, mae, corr = compute_rank_stats(pred_ue, y_ue)
            mse_sum += mse
            mae_sum += mae
            corr_sum += corr

            scheduled_true = batch.scheduled_mask[mask].float().mean().item()
            scheduled_pred = (pred_ue > 1.0).float().mean().item()

            scheduled_pred_sum += float(scheduled_pred)
            scheduled_true_sum += float(scheduled_true)
            n_batches += 1

    nb = max(n_batches, 1)
    return {
        "loss": total_loss_weighted / max(total_samples, 1),
        "mse": mse_sum / nb,
        "mae": mae_sum / nb,
        "corr": corr_sum / nb,
        "scheduled_pred_ratio": scheduled_pred_sum / nb,
        "scheduled_true_ratio": scheduled_true_sum / nb,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=str, required=True,
                    help="teacher labeled train dataset, e.g. data_teacher_ao_train.npz")
    ap.add_argument("--out", type=str, required=True,
                    help="output model path")
    ap.add_argument("--stats_from", type=str, default=None)

    ap.add_argument("--topL_edges", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)

    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--scheduled_bonus", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)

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

    train_loader = DataLoader(train_set, batch_size=int(args.batch_size), shuffle=True)
    val_loader = DataLoader(val_set, batch_size=int(args.batch_size), shuffle=False)

    print(f">>> total graphs: {n_total} | train: {len(train_set)} | val: {len(val_set)}")

    model = PriorityGNN(
        in_channels=5,
        hidden_channels=int(args.hidden),
    ).to(device)

    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    best_val_loss = float("inf")
    best_state = None

    for ep in range(int(args.epochs)):
        model.train()

        train_loss_weighted = 0.0
        train_samples = 0

        train_mse_sum = 0.0
        train_mae_sum = 0.0
        train_corr_sum = 0.0
        train_pred_sched_sum = 0.0
        train_true_sched_sum = 0.0
        train_batches = 0

        for batch in train_loader:
            batch = batch.to(device)

            opt.zero_grad()
            pred = model(batch.x, batch.edge_index, batch.edge_weight).squeeze(-1)  # [num_nodes]

            mask = batch.train_mask
            pred_ue = pred[mask]
            y_ue = batch.y_priority[mask]

            loss = F.smooth_l1_loss(pred_ue, y_ue)
            if not torch.isfinite(loss):
                raise RuntimeError("Training loss became NaN/Inf.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            n = int(mask.sum().item())
            train_loss_weighted += float(loss.item()) * n
            train_samples += n

            mse, mae, corr = compute_rank_stats(pred_ue.detach(), y_ue.detach())
            train_mse_sum += mse
            train_mae_sum += mae
            train_corr_sum += corr

            train_true_sched_sum += float(batch.scheduled_mask[mask].float().mean().item())
            train_pred_sched_sum += float((pred_ue > 1.0).float().mean().item())
            train_batches += 1

        train_loss = train_loss_weighted / max(train_samples, 1)
        nb = max(train_batches, 1)

        train_metrics = {
            "loss": train_loss,
            "mse": train_mse_sum / nb,
            "mae": train_mae_sum / nb,
            "corr": train_corr_sum / nb,
            "scheduled_pred_ratio": train_pred_sched_sum / nb,
            "scheduled_true_ratio": train_true_sched_sum / nb,
        }

        val_metrics = evaluate(model, val_loader, device)

        print(
            f"[Epoch {ep+1:02d}/{args.epochs}] "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"train_mse={train_metrics['mse']:.4f} | "
            f"train_mae={train_metrics['mae']:.4f} | "
            f"train_corr={train_metrics['corr']:.4f} | "
            f"train_pred_sched={train_metrics['scheduled_pred_ratio']:.4f} | "
            f"train_true_sched={train_metrics['scheduled_true_ratio']:.4f} || "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_mse={val_metrics['mse']:.4f} | "
            f"val_mae={val_metrics['mae']:.4f} | "
            f"val_corr={val_metrics['corr']:.4f} | "
            f"val_pred_sched={val_metrics['scheduled_pred_ratio']:.4f} | "
            f"val_true_sched={val_metrics['scheduled_true_ratio']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), args.out)
    print(f">>> Saved supervised priority model to: {args.out}")
    print(f">>> Best val loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()