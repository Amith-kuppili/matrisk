"""Crystal Graph Neural Network model using PyTorch Geometric."""

import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing, global_mean_pool

class CGCNN(nn.Module):
    def __init__(self, node_feature_dim, hidden_dim=128, num_layers=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleList([
            MessagePassing(aggr='add')
            for _ in range(num_layers)
        ])
        self.linear = nn.Linear(node_feature_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.linear(x)
        for conv in self.layers:
            x = conv(x, edge_index)
        out = self.out(global_mean_pool(x, data.batch))
        return out

if __name__ == "__main__":
    pass
