# train_priority_power.py
import argparse
import copy
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from src.sim.sim_config import SimConfig
from src.models.priority_power_gnn import PriorityPowerGNN
from src.datasets.graph_priority_power import load_and_build_graphs_priority_power


def set_seed(seed: int = 1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    Encourage predicted power distribution to not collapse to a constant.
    """
    if pred.numel() <= 1:
        return torch.tensor(0.0, device=pred.device)
    pred_var = torch.var(pred, unbiased=False)
    tgt_var = torch.var(target, unbiased=False)
    return (pred_var - tgt_var) ** 2


def evaluate(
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

    pri_mse_sum = 0.0
    pri_mae_sum = 0.0
    pri_corr_sum = 0.0

    pwr_mae_sched_sum = 0.0
    pwr_rmse_sched_sum = 0.0
    pwr_mae_all_sum = 0.0
    pwr_rmse_all_sum = 0.0

    pred_sched_ratio_sum = 0.0
    true_sched_ratio_sum = 0.0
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
                batch.x, batch.edge_index, batch.edge_weight, base_power=base_power
            )

            ue_mask = batch.train_mask
            sched_mask = batch.train_mask & batch.scheduled_mask
            idle_mask = batch.train_mask & (~batch.scheduled_mask)

            pred_pri_ue = pred_priority[ue_mask]
            y_pri_ue = batch.y_priority[ue_mask]
            loss_priority = F.smooth_l1_loss(pred_pri_ue, y_pri_ue)

            if int(sched_mask.sum().item()) > 0:
                pred_sched = pred_power[sched_mask]
                true_sched = batch.y_power[sched_mask]

                loss_power = F.smooth_l1_loss(pred_sched, true_sched)

                sum_pred = torch.sum(pred_sched)
                sum_true = torch.sum(true_sched)
                loss_sum = (sum_pred - sum_true) ** 2

                loss_var = variance_match_loss(pred_sched, true_sched)

                diff_sched = (pred_sched - true_sched).detach()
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

            diff_all = (pred_power[ue_mask] - batch.y_power[ue_mask]).detach()
            pwr_mae_all = torch.mean(torch.abs(diff_all)).item()
            pwr_rmse_all = torch.sqrt(torch.mean(diff_all ** 2)).item()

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

            mse, mae, corr = compute_rank_stats(pred_pri_ue, y_pri_ue)
            pri_mse_sum += mse
            pri_mae_sum += mae
            pri_corr_sum += corr

            pred_sched_ratio_sum += float((pred_pri_ue > 1.0).float().mean().item())
            true_sched_ratio_sum += float(batch.scheduled_mask[ue_mask].float().mean().item())

            pwr_mae_sched_sum += float(pwr_mae_sched)
            pwr_rmse_sched_sum += float(pwr_rmse_sched)
            pwr_mae_all_sum += float(pwr_mae_all)
            pwr_rmse_all_sum += float(pwr_rmse_all)
            n_batches += 1

    nb = max(n_batches, 1)
    return {
        "loss": total_loss_weighted / max(total_samples, 1),
        "priority_loss": pri_loss_sum / nb,
        "power_loss": pwr_loss_sum / nb,
        "idle_zero_loss": idle_zero_sum / nb,
        "sum_loss": sum_loss_sum / nb,
        "var_loss": var_loss_sum / nb,
        "priority_mse": pri_mse_sum / nb,
        "priority_mae": pri_mae_sum / nb,
        "priority_corr": pri_corr_sum / nb,
        "pred_sched_ratio": pred_sched_ratio_sum / nb,
        "true_sched_ratio": true_sched_ratio_sum / nb,
        "power_mae_sched": pwr_mae_sched_sum / nb,
        "power_rmse_sched": pwr_rmse_sched_sum / nb,
        "power_mae_all": pwr_mae_all_sum / nb,
        "power_rmse_all": pwr_rmse_all_sum / nb,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--stats_from", type=str, default=None)

    ap.add_argument("--topL_edges", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)

    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--scheduled_bonus", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument("--lambda_priority", type=float, default=1.0)
    ap.add_argument("--lambda_power", type=float, default=3.0)
    ap.add_argument("--lambda_idle_zero", type=float, default=1.0)
    ap.add_argument("--lambda_sum", type=float, default=0.2)
    ap.add_argument("--lambda_var", type=float, default=1.0)

    ap.add_argument("--base_power_mode", type=str, default="half", choices=["half", "full", "const"])
    ap.add_argument("--base_power_value", type=float, default=0.5)
    ap.add_argument("--residual_scale", type=float, default=0.35)

    ap.add_argument("--power_warmup_epochs", type=int, default=8)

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

    train_loader = DataLoader(train_set, batch_size=int(args.batch_size), shuffle=True)
    val_loader = DataLoader(val_set, batch_size=int(args.batch_size), shuffle=False)

    print(f">>> total graphs: {n_total} | train: {len(train_set)} | val: {len(val_set)}")
    print(
        f">>> lambdas: priority={args.lambda_priority}, power={args.lambda_power}, "
        f"idle_zero={args.lambda_idle_zero}, sum={args.lambda_sum}, var={args.lambda_var}"
    )
    print(
        f">>> base_mode={args.base_power_mode}, base_value={args.base_power_value}, "
        f"residual_scale={args.residual_scale}, power_warmup_epochs={args.power_warmup_epochs}"
    )

    model = PriorityPowerGNN(
        in_channels=5,
        hidden_channels=int(args.hidden),
        pmax=float(cfg.pmax),
        residual_scale=float(args.residual_scale),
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

        # warmup: 先穩住 priority，再放大 power supervision
        power_scale = 1.0 if ep >= int(args.power_warmup_epochs) else 0.2

        train_loss_weighted = 0.0
        train_samples = 0

        pri_loss_sum = 0.0
        pwr_loss_sum = 0.0
        idle_zero_sum = 0.0
        sum_loss_sum = 0.0
        var_loss_sum = 0.0

        pri_mse_sum = 0.0
        pri_mae_sum = 0.0
        pri_corr_sum = 0.0

        pwr_mae_sched_sum = 0.0
        pwr_rmse_sched_sum = 0.0
        pwr_mae_all_sum = 0.0
        pwr_rmse_all_sum = 0.0

        pred_sched_ratio_sum = 0.0
        true_sched_ratio_sum = 0.0
        n_batches = 0

        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()

            base_power = build_base_power(
                num_nodes=batch.x.shape[0],
                ue_mask=batch.train_mask,
                pmax=float(cfg.pmax),
                mode=args.base_power_mode,
                const_ratio=float(args.base_power_value),
                device=device,
            )

            pred_priority, pred_power = model(
                batch.x, batch.edge_index, batch.edge_weight, base_power=base_power
            )

            ue_mask = batch.train_mask
            sched_mask = batch.train_mask & batch.scheduled_mask
            idle_mask = batch.train_mask & (~batch.scheduled_mask)

            pred_pri_ue = pred_priority[ue_mask]
            y_pri_ue = batch.y_priority[ue_mask]
            loss_priority = F.smooth_l1_loss(pred_pri_ue, y_pri_ue)

            if int(sched_mask.sum().item()) > 0:
                pred_sched = pred_power[sched_mask]
                true_sched = batch.y_power[sched_mask]

                loss_power = F.smooth_l1_loss(pred_sched, true_sched)

                sum_pred = torch.sum(pred_sched)
                sum_true = torch.sum(true_sched)
                loss_sum = (sum_pred - sum_true) ** 2

                loss_var = variance_match_loss(pred_sched, true_sched)

                diff_sched = (pred_sched - true_sched).detach()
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

            diff_all = (pred_power[ue_mask] - batch.y_power[ue_mask]).detach()
            pwr_mae_all = torch.mean(torch.abs(diff_all)).item()
            pwr_rmse_all = torch.sqrt(torch.mean(diff_all ** 2)).item()

            loss = (
                float(args.lambda_priority) * loss_priority
                + power_scale * float(args.lambda_power) * loss_power
                + power_scale * float(args.lambda_idle_zero) * loss_idle_zero
                + power_scale * float(args.lambda_sum) * loss_sum
                + power_scale * float(args.lambda_var) * loss_var
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Training loss became NaN/Inf.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            n = int(ue_mask.sum().item())
            train_loss_weighted += float(loss.item()) * n
            train_samples += n

            pri_loss_sum += float(loss_priority.item())
            pwr_loss_sum += float(loss_power.item())
            idle_zero_sum += float(loss_idle_zero.item())
            sum_loss_sum += float(loss_sum.item())
            var_loss_sum += float(loss_var.item())

            mse, mae, corr = compute_rank_stats(pred_pri_ue.detach(), y_pri_ue.detach())
            pri_mse_sum += mse
            pri_mae_sum += mae
            pri_corr_sum += corr

            pred_sched_ratio_sum += float((pred_pri_ue > 1.0).float().mean().item())
            true_sched_ratio_sum += float(batch.scheduled_mask[ue_mask].float().mean().item())

            pwr_mae_sched_sum += float(pwr_mae_sched)
            pwr_rmse_sched_sum += float(pwr_rmse_sched)
            pwr_mae_all_sum += float(pwr_mae_all)
            pwr_rmse_all_sum += float(pwr_rmse_all)
            n_batches += 1

        train_loss = train_loss_weighted / max(train_samples, 1)
        nb = max(n_batches, 1)

        val_metrics = evaluate(
            model=model,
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

        print(
            f"[Epoch {ep+1:02d}/{args.epochs}] "
            f"power_scale={power_scale:.2f} | "
            f"train_loss={train_loss:.6f} | "
            f"train_pri={pri_loss_sum/nb:.6f} | "
            f"train_pwr={pwr_loss_sum/nb:.6f} | "
            f"train_idle0={idle_zero_sum/nb:.6f} | "
            f"train_sum={sum_loss_sum/nb:.6f} | "
            f"train_var={var_loss_sum/nb:.6f} | "
            f"train_pri_mse={pri_mse_sum/nb:.6f} | "
            f"train_pri_mae={pri_mae_sum/nb:.6f} | "
            f"train_pri_corr={pri_corr_sum/nb:.4f} | "
            f"train_pred_sched={pred_sched_ratio_sum/nb:.4f} | "
            f"train_true_sched={true_sched_ratio_sum/nb:.4f} | "
            f"train_p_mae_sched={pwr_mae_sched_sum/nb:.6f} | "
            f"train_p_rmse_sched={pwr_rmse_sched_sum/nb:.6f} || "
            f"val_loss={val_metrics['loss']:.6f} | "
            f"val_pri={val_metrics['priority_loss']:.6f} | "
            f"val_pwr={val_metrics['power_loss']:.6f} | "
            f"val_idle0={val_metrics['idle_zero_loss']:.6f} | "
            f"val_sum={val_metrics['sum_loss']:.6f} | "
            f"val_var={val_metrics['var_loss']:.6f} | "
            f"val_pri_mse={val_metrics['priority_mse']:.6f} | "
            f"val_pri_mae={val_metrics['priority_mae']:.6f} | "
            f"val_pri_corr={val_metrics['priority_corr']:.4f} | "
            f"val_pred_sched={val_metrics['pred_sched_ratio']:.4f} | "
            f"val_true_sched={val_metrics['true_sched_ratio']:.4f} | "
            f"val_p_mae_sched={val_metrics['power_mae_sched']:.6f} | "
            f"val_p_rmse_sched={val_metrics['power_rmse_sched']:.6f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), args.out)
    print(f">>> Saved improved residual shared priority+power model to: {args.out}")
    print(f">>> Best val loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()