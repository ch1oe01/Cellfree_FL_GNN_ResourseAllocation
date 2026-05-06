# graph_common.py
import numpy as np
import torch
from torch_geometric.data import Data


def load_npz_stats(npz_path: str):
    d = np.load(npz_path)
    mu = float(d.get("beta_mu_db", 0.0))
    sigma = float(d.get("beta_sigma_db", 1.0))
    sigma = max(sigma, 1e-6)
    return mu, sigma


def load_and_build_graphs(
    npz_path: str,
    topL_edges: int = 8,
    stats_from: str | None = None,
):
    """
    Common graph builder for power regression / FL / inference.

    Required fields:
      beta   : [N,A,U]
      ue_pos : [N,U,3]
      ap_pos : [N,A,3]
      pilot  : [N,U]

    Optional:
      p      : [N,U] power labels
    """
    print(f"Loading common graph dataset from {npz_path}...")
    data = np.load(npz_path)

    required = ["beta", "ue_pos", "ap_pos", "pilot"]
    for key in required:
        if key not in data.files:
            raise KeyError(f"{npz_path} missing required field: {key}")

    beta = data["beta"]
    ue_pos = data["ue_pos"]
    ap_pos = data["ap_pos"]
    pilot = data["pilot"]
    p_all = data["p"] if "p" in data.files else None

    N, A, U = beta.shape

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

        y = np.zeros((num_nodes, 1), dtype=np.float32)
        if p_all is not None:
            y[A:, 0] = p_all[i].astype(np.float32)

        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[A:] = True

        graph = Data(
            x=torch.tensor(x, dtype=torch.float32),
            edge_index=edge_index,
            edge_weight=edge_weight,
            y=torch.tensor(y, dtype=torch.float32),
            train_mask=train_mask,
        )
        graph.drop_id = torch.tensor([i], dtype=torch.long)
        dataset.append(graph)

    print(f"Built {len(dataset)} common graphs | A={A}, U={U}")
    return dataset