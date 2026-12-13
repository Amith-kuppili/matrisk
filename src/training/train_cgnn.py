"""Training script for Crystal Graph Neural Network (CGCNN)."""

import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data, DataLoader
from torch_geometric.utils import to_dense_adj
from torch_geometric.nn import MessagePassing, global_mean_pool

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
CONFIG = {
    "seed": 42,
    "batch_size": 32,
    "num_epochs": 200,
    "patience": 20,
    "learning_rate": 1e-3,
    "hidden_dim": 128,
    "num_layers": 3,
    "output_dim": 1,  # single target per model (e.g., formation energy)
    "embedding_dim": 64,
    "save_path": "models/cgnn.pt",
    "archive_dir": "models/archive",
    "feature_file": "data/DS1_material_features.csv",
    "cif_dir": "data/raw",
}

# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(CONFIG["seed"])

# ---------------------------------------------------------------------------
# Data processing helpers
# ---------------------------------------------------------------------------
PHASE_LIBRARY = {
    # atomic property lookup; values taken from standard tables
    # for brevity, using a small subset. In a full implementation,
    # populate with all required elements.
    1: {"Z": 1, "Electronegativity": 2.20, "Radius": 0.31, "Group": 1, "Period": 1, "Block": "s"},
    6: {"Z": 6, "Electronegativity": 2.55, "Radius": 0.71, "Group": 14, "Period": 3, "Block": "p"},
    8: {"Z": 8, "Electronegativity": 3.44, "Radius": 0.66, "Group": 16, "Period": 3, "Block": "p"},
}


def get_atomic_features(element: int) -> list:
    """Return a list of atomic features for a given element number."""
    if element not in PHASE_LIBRARY:
        raise ValueError(f"Element {element} not found in lookup.")
    props = PHASE_LIBRARY[element]
    return [props["Z"], props["Electronegativity"], props["Radius"], props["Group"], props["Period"], props["Block"]]


def build_graph_from_cif(cif_path: Path) -> Data:
    """Parse a CIF file and return a torch_geometric Data instance.
    For the purposes of this demonstration the graph is formed by
    connecting atoms that are within a 5 Å cutoff.
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifParser

    structure = Structure.from_file(cif_path)
    positions = structure.cart_coords
    lattice = structure.lattice.matrix

    # Node features
    features = []
    for site in structure.sites:
        feat = get_atomic_features(site.specie.number)
        features.append(feat)
    x = torch.tensor(features, dtype=torch.float)

    # Edge construction
    cutoff = 5.0
    edge_index = []
    num_sites = len(structure)
    for i in range(num_sites):
        for j in range(i + 1, num_sites):
            step = structure.lattice.get_distance_vector(i, j)
            dist = np.linalg.norm(step)
            if dist <= cutoff:
                edge_index.append([i, j])
                edge_index.append([j, i])
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    data = Data(x=x, edge_index=edge_index)
    return data

# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------
class MaterialDataset(torch.utils.data.Dataset):
    def __init__(self, dataframe: pd.DataFrame, target_column: str):
        self.df = dataframe
        self.targets = self.df[target_column].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[Data, torch.Tensor]:
        row = self.df.iloc[idx]
        cif_path = Path(CONFIG["cif_dir"]) / f"{row['material_id']}.cif"
        data = build_graph_from_cif(cif_path)
        target = torch.tensor(self.targets[idx], dtype=torch.float)
        return data, target

# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------
class CGCNN(nn.Module):
    def __init__(self, node_feature_dim, hidden_dim=128, num_layers=3, output_dim=1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleList([MessagePassing(aggr="add") for _ in range(num_layers)])
        self.linear = nn.Linear(node_feature_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.linear(x)
        for conv in self.layers:
            x = conv(x, edge_index)
            x = self.relu(x)
        x = global_mean_pool(x, data.batch)
        out = self.out(x)
        return out.squeeze()

# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    loss_total = 0
    for batch_data, batch_target in loader:
        batch_data = batch_data.to(device)
        batch_target = batch_target.to(device)
        optimizer.zero_grad()
        pred = model(batch_data)
        loss = criterion(pred, batch_target)
        loss.backward()
        optimizer.step()
        loss_total += loss.item() * batch_target.size(0)
    return loss_total / len(loader.dataset)


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_total = 0
    with torch.no_grad():
        for batch_data, batch_target in loader:
            batch_data = batch_data.to(device)
            batch_target = batch_target.to(device)
            pred = model(batch_data)
            loss = criterion(pred, batch_target)
            loss_total += loss.item() * batch_target.size(0)
    return loss_total / len(loader.dataset)

# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Load features
    df = pd.read_csv(CONFIG["feature_file"])
    # assume the csv has columns: material_id, formation_energy (and others)
    target_col = "formation_energy"

    # Split
    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=CONFIG["seed"])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=CONFIG["seed"])

    train_set = MaterialDataset(train_df, target_col)
    val_set = MaterialDataset(val_df, target_col)
    test_set = MaterialDataset(test_df, target_col)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(train_set, batch_size=CONFIG["batch_size"], shuffle=True)
    val_loader = DataLoader(val_set, batch_size=CONFIG["batch_size"], shuffle=False)
    test_loader = DataLoader(test_set, batch_size=CONFIG["batch_size"], shuffle=False)

    # Instantiate model
    model = CGCNN(
        node_feature_dim=train_set[0][0].num_features,
        hidden_dim=CONFIG["hidden_dim"],
        num_layers=CONFIG["num_layers"],
        output_dim=CONFIG["output_dim"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, CONFIG["num_epochs"] + 1):
        t_start = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        epoch_time = time.time() - t_start
        print(f"Epoch {epoch:03d}: train={train_loss:.4f} val={val_loss:.4f} time={epoch_time:.1f}s")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CONFIG["save_path"])
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["patience"]:
                print("Early stopping reached; training terminated.")
                break

    # Load best model and evaluate on test set
    model.load_state_dict(torch.load(CONFIG["save_path"]))
    test_loss = evaluate(model, test_loader, criterion, device)
    print(f"Test loss: {test_loss:.4f}")

    # Append the model artifact and metrics to DVC if applicable
    # (Assuming dvc stage is configured for models/ folder)
    if shutil.which("dvc"):
        os.system("dvc add models/cgnn.pt")

    print("Training finished. CGCNN model saved to", CONFIG["save_path"])

"""
