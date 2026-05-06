# priority_power_gnn.py
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class PriorityPowerGNN(torch.nn.Module):
    """
    Shared encoder + two heads:
      1) priority head  -> scalar score per node
      2) residual power head -> delta power around a base power

    Final power:
      p = clamp(base_power + delta, 0, pmax)
    """

    def __init__(
        self,
        in_channels: int = 5,
        hidden_channels: int = 64,
        pmax: float = 0.1,
        residual_scale: float = 0.5,
    ):
        super().__init__()
        self.pmax = float(pmax)
        self.residual_scale = float(residual_scale)

        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)

        self.priority_head = torch.nn.Linear(hidden_channels, 1)

        self.power_mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_channels, hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_channels, hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_channels, 1),
        )

    def forward(self, x, edge_index, edge_weight, base_power=None):
        h = self.conv1(x, edge_index, edge_weight)
        h = F.relu(h)

        h = self.conv2(h, edge_index, edge_weight)
        h = F.relu(h)

        h = self.conv3(h, edge_index, edge_weight)
        h = F.relu(h)

        priority = self.priority_head(h).squeeze(-1)

        # residual in [-residual_scale * pmax, +residual_scale * pmax]
        delta = self.residual_scale * self.pmax * torch.tanh(
            self.power_mlp(h).squeeze(-1)
        )

        if base_power is None:
            base_power = torch.full_like(delta, 0.5 * self.pmax)

        power = torch.clamp(base_power + delta, min=0.0, max=self.pmax)
        return priority, power