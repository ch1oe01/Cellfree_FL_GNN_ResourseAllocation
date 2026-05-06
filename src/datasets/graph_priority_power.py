# graph_priority_power.py
import numpy as np
import torch
from torch_geometric.data import Data


def load_npz_stats(npz_path: str):
    d = np.load(npz_path)
    mu = float(d.get("beta_mu_db", 0.0))
    sigma = float(d.get("beta_sigma_db", 1.0))
    sigma = max(sigma, 1e-6)
    return mu, sigma


def _normalize_01(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = x.astype(np.float32)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < eps:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mn) / (mx - mn + eps)).astype(np.float32)


def build_priority_labels(
    beta_AU: np.ndarray,
    A_UA: np.ndarray | None,
    S_UK: np.ndarray,
    scheduled_bonus: float = 1.0,
) -> np.ndarray:
    """
    priority_u = normalized_cluster_gain_u + scheduled_bonus * scheduled_u
    """
    A, U = beta_AU.shape
    scheduled = (S_UK.sum(axis=1) > 0).astype(np.float32)

    if A_UA is not None:
        if A_UA.shape != (U, A):
            raise ValueError(f"A shape mismatch: got {A_UA.shape}, expected {(U, A)}")
        cluster_gain = np.zeros((U,), dtype=np.float32)
        for u in range(U):
            aps = np.where(A_UA[u] == 1)[0]
            if aps.size == 0:
                cluster_gain[u] = float(np.max(beta_AU[:, u]))
            else:
                cluster_gain[u] = float(np.sum(beta_AU[aps, u]))
    else:
        cluster_gain = np.max(beta_AU, axis=0).astype(np.float32)

    gain_norm = _normalize_01(cluster_gain)
    y_priority = gain_norm + float(scheduled_bonus) * scheduled
    return y_priority.astype(np.float32)


def load_and_build_graphs_priority_power(
    npz_path: str,
    topL_edges: int = 8,
    stats_from: str | None = None,
    scheduled_bonus: float = 1.0,
):
    """
    Build graph dataset for:
      - priority learning
      - power learning

    Required fields:
      beta   : [N,A,U]
      ue_pos : [N,U,3]
      ap_pos : [N,A,3]
      pilot  : [N,U]
      S      : [N,U,K]
      p      : [N,U]

    Optional:
      A      : [N,U,A]
    """
    print(f"Loading priority+power dataset from {npz_path}...")
    data = np.load(npz_path)

    required = ["beta", "ue_pos", "ap_pos", "pilot", "S", "p"]
    for key in required:
        if key not in data.files:
            raise KeyError(f"{npz_path} missing required field: {key}")

    beta = data["beta"]
    ue_pos = data["ue_pos"]
    ap_pos = data["ap_pos"]
    pilot = data["pilot"]
    S_all = data["S"]
    p_all = data["p"]
    A_all = data["A"] if "A" in data.files else None

    N, A, U = beta.shape
    _, U2, K = S_all.shape
    if U2 != U:
        raise ValueError(f"S shape mismatch: beta U={U}, S U={U2}")

    if stats_from is None:
        mu = float(data.get("beta_mu_db", 0.0))
        sigma = float(data.get("beta_sigma_db", 1.0))
    else:
        mu, sigma = load_npz_stats(stats_from)
    sigma = max(float(sigma), 1e-6)

    tau_p = int(np.max(pilot) + 1) if pilot.size > 0 else 1
    tau_p = max(tau_p, 1)

    topL_edges = int(topL_edges)
    topL_edges = max(1, min(topL_edges, A))

    dataset = []
    for i in range(N):
        num_nodes = A + U

        x = np.zeros((num_nodes, 5), dtype=np.float32)

        # AP nodes
        x[:A, 0] = 0.0
        x[:A, 1:4] = ap_pos[i] / 1000.0
        x[:A, 4] = 0.0

        # UE nodes
        x[A:, 0] = 1.0
        x[A:, 1:4] = ue_pos[i] / 1000.0
        x[A:, 4] = (pilot[i].astype(np.float32) / max(tau_p - 1, 1)).astype(np.float32)

        beta_db = 10.0 * np.log10(beta[i] + 1e-12)
        z = (beta_db - mu) / sigma
        beta_w = 1.0 / (1.0 + np.exp(-z))
        beta_w = np.clip(beta_w, 1e-4, 1.0).astype(np.float32)

        edge_indices = []
        edge_weights = []

        for u in range(U):
            ap_idx = np.argsort(-beta[i, :, u])[:topL_edges]
            ue_idx = A + u
            for a in ap_idx:
                w = float(beta_w[a, u])
                edge_indices.append([int(a), int(ue_idx)])
                edge_indices.append([int(ue_idx), int(a)])
                edge_weights.extend([w, w])

        if len(edge_indices) == 0:
            raise RuntimeError(f"Graph {i} has zero edges. Check topL_edges or beta.")

        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(edge_weights, dtype=torch.float32)

        A_i = A_all[i] if A_all is not None else None
        y_ue_priority = build_priority_labels(
            beta_AU=beta[i],
            A_UA=A_i,
            S_UK=S_all[i],
            scheduled_bonus=float(scheduled_bonus),
        )

        y_priority = np.zeros((num_nodes,), dtype=np.float32)
        y_priority[A:] = y_ue_priority

        y_power = np.zeros((num_nodes,), dtype=np.float32)
        y_power[A:] = p_all[i].astype(np.float32)

        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[A:] = True

        scheduled_mask = torch.zeros(num_nodes, dtype=torch.bool)
        scheduled_mask[A:] = torch.tensor((S_all[i].sum(axis=1) > 0), dtype=torch.bool)

        graph = Data(
            x=torch.tensor(x, dtype=torch.float32),
            edge_index=edge_index,
            edge_weight=edge_weight,
            y_priority=torch.tensor(y_priority, dtype=torch.float32),
            y_power=torch.tensor(y_power, dtype=torch.float32),
            train_mask=train_mask,
            scheduled_mask=scheduled_mask,
        )
        graph.drop_id = torch.tensor([i], dtype=torch.long)
        dataset.append(graph)

    print(f"Built {len(dataset)} priority+power graphs | A={A}, U={U}, K={K}")
    return dataset