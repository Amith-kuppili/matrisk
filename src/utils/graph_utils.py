"""Utility functions to convert pymatgen structures to torch_geometric data objects.

The implementation uses a minimal set of features as described in the task:
- Node features: atomic number, electronegativity, atomic radius, group, period, block.
- Edge features: bond distance.

The graph is constructed using the nearest neighbours up to a cutoff of 5 Å (typical for bulk materials).

The function returns a :class:`torch_geometric.data.Data` instance with attributes:
- ``x`` : tensor of shape (num_nodes, node_feature_dim)
- ``edge_index`` : sparse graph connectivity
- ``edge_attr`` : edge features (bond distances)
- ``pos`` : cartesian coordinates (for potential use)
"""

import math
from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Structure
from torch_geometric.data import Data

# ---- Helper functions ----

def _atomic_features(element) -> list[float]:
    """Return a list of numeric features for a pymatgen Element.

    The mapping follows the order in the spec: atomic number, electronegativity,
    atomic radius, group, period, block.
    """
    # Periodic table lookup
    atomic_number = element.atomic_number
    electronegativity = element.X  # pya simple per choice
    atomic_radius = element.atomic_radius or 0.0
    group = element.group or 0
    period = element.period or 0
    block = element.block or ""
    # Encode block as integer: s=0, p=1, d=2, f=3 (default -1)
    block_map = {"s": 0, "p": 1, "d": 2, "f": 3}
    block_id = block_map.get(block.lower(), -1)
    return [atomic_number, electronegativity, atomic_radius, group, period, block_id]


def structure_to_graph(structure: Structure, cutoff: float = 5.0) -> Data:
    """Convert a pymatgen Structure to a PyTorch Geometric Data object.

    Parameters
    ----------
    structure : Structure
        Pymatgen structure instance.
    cutoff : float, optional
        Cutoff distance (Å) for considering a bond.
    """
    # Node features
    node_feats = np.array([_atomic_features(at) for at in structure.composition.elements], dtype=float)
    # Coordinates
    coords = np.array(structure.cart_coords, dtype=float)

    # Build graph edges: shortest bonds within cutoff
    num_atoms = len(structure)
    row, col, dist = [], [], []
    for i in range(num_atoms):
        for j in range(i + 1, num_atoms):
            d = np.linalg.norm(coords[i] - coords[j])
            if d <= cutoff:
                row.append(i)
                col.append(j)
                dist.append(d)
                # undirected
                row.append(j)
                col.append(i)
                dist.append(d)
    if len(row) == 0:
        # No neighbors within cutoff, create self loop
        row = [i for i in range(num_atoms) for _ in range(2)]
        col = [i for i in range(num_atoms) for _ in range(2)]
        dist = [0.0] * (2 * num_atoms)

    edge_index = torch.tensor([row, col], dtype=torch.long)
    edge_attr = torch.tensor(dist, dtype=torch.float).unsqueeze(1)  # shape (num_edges,1)

    data = Data(
        x=torch.tensor(node_feats, dtype=torch.float),
        pos=torch.tensor(coords, dtype=torch.float),
        edge_index=edge_index,
        edge_attr=edge_attr,
    )
    return data

# End of file
