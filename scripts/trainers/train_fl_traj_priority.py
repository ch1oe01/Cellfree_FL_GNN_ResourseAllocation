# train_fl_traj_priority.py
import argparse
import copy
import glob
import os
import random
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from src.models.priority_gnn import PriorityGNN


def set_seed(seed: int = 1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def build_graphs_priority_from_labeled_npz(
    npz_path: str,
    stats_from: str,
    topL_edges: int = 8,
    scheduled_bonus: float = 1.0,
):
    d = np.load(npz_path)

    required = ["beta", "pilot", "ue_pos", "ap_pos", "A", "S"]
    for key in required:
        if key not in d.files:
            raise KeyError(f"{npz_path} missing required field: {key}")

    beta = d["beta"]
    pilot = d["pilot"]
    ue_pos = d["ue_pos"]
    ap_pos = d["ap_pos"]
    A_all = d["A"]
    S_all = d["S"]

    mu, sigma = load_npz_stats(stats_from)
    sigma = max(float(sigma), 1e-6)

    beta_f = flatten_traj_array(beta, 2)
    pilot_f = flatten_traj_array(pilot, 1)
    A_f = flatten_traj_array(A_all, 2)
    S_f = flatten_traj_array(S_all, 2)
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

        y = np.zeros((num_nodes,), dtype=np.float32)
        y[A:] = y_priority

        scheduled_mask = torch.zeros(num_nodes, dtype=torch.bool)
        scheduled_mask[A:] = torch.tensor(
            (S_i.sum(axis=1) > 0),
            dtype=torch.bool,
        )

        graph = Data(
            x=torch.tensor(x, dtype=torch.float32),
            edge_index=edge_index,
            edge_weight=edge_weight,
            y=torch.tensor(y, dtype=torch.float32),
            train_mask=train_mask,
            scheduled_mask=scheduled_mask,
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

    每張 graph 用 UE 平均 priority label 作為分數，
    再由低到高排序切給 clients。
    """
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")

    scores = []

    for i, g in enumerate(dataset):
        if hasattr(g, "y_priority"):
            y_pri = g.y_priority
        elif hasattr(g, "y"):
            y_pri = g.y
        else:
            raise RuntimeError(
                "Graph missing y_priority/y field for priority-based split."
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

        for g in ds:
            if hasattr(g, "y_priority"):
                y_pri = g.y_priority
            elif hasattr(g, "y"):
                y_pri = g.y
            else:
                y_pri = None

            if y_pri is not None:
                priority_means.append(float(y_pri[g.train_mask].mean().item()))

            if hasattr(g, "scheduled_mask"):
                sched_ratios.append(
                    float(g.scheduled_mask[g.train_mask].float().mean().item())
                )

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
        else:
            msg += " | sched_ratio=N/A"

        print(msg)


def train_one_local_epoch(model, loader, optimizer, device):
    model.train()

    total_loss = 0.0
    total_count = 0

    for batch in loader:
        batch = batch.to(device)

        optimizer.zero_grad()

        pred = model(
            batch.x,
            batch.edge_index,
            batch.edge_weight,
        ).squeeze(-1)

        loss = F.smooth_l1_loss(
            pred[batch.train_mask],
            batch.y[batch.train_mask],
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Local training loss became NaN/Inf.")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        n = int(batch.train_mask.sum().item())
        total_loss += float(loss.item()) * n
        total_count += n

    return total_loss / max(total_count, 1)


@torch.no_grad()
def evaluate_global_model(model, client_loaders, device):
    model.eval()

    total_loss = 0.0
    total_count = 0

    for loader in client_loaders:
        for batch in loader:
            batch = batch.to(device)

            pred = model(
                batch.x,
                batch.edge_index,
                batch.edge_weight,
            ).squeeze(-1)

            loss = F.smooth_l1_loss(
                pred[batch.train_mask],
                batch.y[batch.train_mask],
                reduction="sum",
            )

            total_loss += float(loss.item())
            total_count += int(batch.train_mask.sum().item())

    return total_loss / max(total_count, 1)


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

        dataset = build_graphs_priority_from_labeled_npz(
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

        ds = build_graphs_priority_from_labeled_npz(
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


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--train_prefix", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--stats_from", type=str, required=True)

    ap.add_argument("--topL_edges", type=int, default=8)
    ap.add_argument("--scheduled_bonus", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=64)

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

    global_model = PriorityGNN(
        in_channels=5,
        hidden_channels=int(args.hidden),
    ).to(device)

    best_state = copy.deepcopy(global_model.state_dict())
    best_metric = float("inf")

    num_clients = len(client_datasets)
    cpr = min(int(args.clients_per_round), num_clients)

    print(
        f">>> FL config | split_mode={args.split_mode}, "
        f"num_clients={num_clients}, rounds={args.rounds}, "
        f"clients_per_round={cpr}, local_epochs={args.local_epochs}, "
        f"batch_size={args.batch_size}"
    )

    print(f">>> client sizes: {client_sizes}")

    for rnd in range(int(args.rounds)):
        sampled = np.random.choice(num_clients, size=cpr, replace=False).tolist()

        local_states = []
        local_weights = []
        local_losses = []

        for cid in sampled:
            local_model = PriorityGNN(
                in_channels=5,
                hidden_channels=int(args.hidden),
            ).to(device)

            local_model.load_state_dict(copy.deepcopy(global_model.state_dict()))

            optimizer = torch.optim.Adam(
                local_model.parameters(),
                lr=float(args.lr),
                weight_decay=float(args.weight_decay),
            )

            last_loss = None

            for _ in range(int(args.local_epochs)):
                last_loss = train_one_local_epoch(
                    model=local_model,
                    loader=client_loaders[cid],
                    optimizer=optimizer,
                    device=device,
                )

            local_states.append(copy.deepcopy(local_model.state_dict()))
            local_weights.append(float(client_sizes[cid]))
            local_losses.append(float(last_loss))

        new_global_state = fedavg(local_states, local_weights)
        global_model.load_state_dict(new_global_state)

        global_metric = evaluate_global_model(
            model=global_model,
            client_loaders=client_loaders,
            device=device,
        )

        print(
            f"[Round {rnd + 1:02d}/{args.rounds}] "
            f"sampled_clients={sampled} | "
            f"avg_local_loss={np.mean(local_losses):.6f} | "
            f"global_train_loss={global_metric:.6f}"
        )

        if global_metric < best_metric:
            best_metric = global_metric
            best_state = copy.deepcopy(global_model.state_dict())

        if args.save_every_round:
            round_path = args.out.replace(".pth", f".round{rnd + 1:02d}.pth")
            torch.save(global_model.state_dict(), round_path)

    global_model.load_state_dict(best_state)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    torch.save(global_model.state_dict(), args.out)

    print(f">>> Saved best FL traj priority model to: {args.out}")
    print(f">>> Best global_train_loss: {best_metric:.6f}")


if __name__ == "__main__":
    main()