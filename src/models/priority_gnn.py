# priority_gnn.py
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class PriorityGNN(torch.nn.Module):
    """
    Predict a scalar priority score per node.
    We only train/evaluate on UE nodes.
    """
    def __init__(self, in_channels: int = 5, hidden_channels: int = 64):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.head = torch.nn.Linear(hidden_channels, 1)

    def forward(self, x, edge_index, edge_weight):
        h = self.conv1(x, edge_index, edge_weight)
        h = F.relu(h)

        h = self.conv2(h, edge_index, edge_weight)
        h = F.relu(h)

        h = self.conv3(h, edge_index, edge_weight)
        h = F.relu(h)

        score = self.head(h)  # [num_nodes, 1]
        return score