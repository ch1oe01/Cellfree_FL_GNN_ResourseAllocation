import numpy as np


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
    Non-IID split by average edge_weight。

    每張 graph 使用 edge_weight.mean() 當作 channel quality score。
    由低到高排序後切給 clients。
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
    Non-IID split by average UE priority label。

    每張 graph 使用 UE nodes 的平均 priority label 作為排序依據。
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


def summarize_client_split(client_sets):
    """
    印出每個 client 的資料分布。
    支援一般 graph、priority graph、priority-power graph。
    """
    print(">>> Client split summary:")

    for cid, client_data in enumerate(client_sets):
        if len(client_data) == 0:
            print(f"    Client {cid}: empty")
            continue

        edge_means = [float(g.edge_weight.mean().item()) for g in client_data]

        msg = (
            f"    Client {cid}: n={len(client_data)} | "
            f"edge_w mean={np.mean(edge_means):.4f}, "
            f"edge_w range=[{np.min(edge_means):.4f},{np.max(edge_means):.4f}]"
        )

        priority_means = []
        for g in client_data:
            if hasattr(g, "y_priority"):
                priority_means.append(float(g.y_priority[g.train_mask].mean().item()))
            elif hasattr(g, "y"):
                priority_means.append(float(g.y[g.train_mask].mean().item()))

        if len(priority_means) > 0:
            msg += (
                f" | priority mean={np.mean(priority_means):.4f}, "
                f"priority range=[{np.min(priority_means):.4f},{np.max(priority_means):.4f}]"
            )

        sched_ratios = []
        for g in client_data:
            if hasattr(g, "scheduled_mask"):
                sched_ratios.append(
                    float(g.scheduled_mask[g.train_mask].float().mean().item())
                )

        if len(sched_ratios) > 0:
            msg += f" | sched_ratio mean={np.mean(sched_ratios):.4f}"

        power_means = []
        for g in client_data:
            if hasattr(g, "y_power"):
                power_means.append(float(g.y_power[g.train_mask].mean().item()))

        if len(power_means) > 0:
            msg += f" | power mean={np.mean(power_means):.6f}"

        print(msg)