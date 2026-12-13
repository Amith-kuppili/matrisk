# src/training/train_pinn.py
"""
Training script for Physics‑Informed Neural Network (PINN).
The script loads the CGCNN predictions, applies physics‑based constraints
and trains a lightweight network that corrects the raw predictions.
"""

import logging, os, json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from torch_geometric.data import Data
import optuna
import mlflow

# -------------------------------------------------------------
# Configuration – keep consistent with CGCNN script
# -------------------------------------------------------------
CONFIG = {
    "seed": 42,
    "batch_size": 32,
    "num_epochs": 200,
    "patience": 20,
    "learning_rate": 1e-4,
    "mlflow_experiment": "Material_Intelligence_PINN",
    "feature_file": "data/DS1_material_features.csv",
    "cgnn_oof_file": "models/cgnn_oof.csv",
    "save_path": "models/pinn.pt",
}

# -------------------------------------------------------------
# Helper – simple PINN model wrapping a CGCNN encoder
# -------------------------------------------------------------
class PINN(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int = 1):
        super().__init__()
        # Use a small fully‑connected head that takes CGCNN embeddings
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.lambda_phys = 10.0  # physics loss weight

    def forward(self, embedding, raw_pred):
        corrected = self.head(embedding)
        return corrected

    def physics_loss(self, corrected, raw):
        # Example constraints
        loss = 0.0
        # Band gap must be >=0
        if "band_gap" in raw:
            loss += torch.mean(nn.ReLU()(0.0 - raw["band_gap"]))
        # Elastic constants should be positive
        if "bulk_modulus" in raw:
            loss += torch.mean(nn.ReLU()(0.0 - raw["bulk_modulus"]))
        return self.lambda_phys * loss

# -------------------------------------------------------------
# Dataset – return CGCNN embedding + raw predictions
# -------------------------------------------------------------
class PINNDataset(torch.utils.data.Dataset):
    def __init__(self, df, cgnn_preds, target_col="formation_energy"):
        self.df = df
        self.cgnn_preds = cgnn_preds
        self.targets = self.df[target_col].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Assume we saved an embedding column in DF; for stub we use zeros
        embedding = torch.zeros(CONFIG["hidden_dim"], dtype=torch.float)
        raw = {"band_gap": torch.tensor(0.0), "bulk_modulus": torch.tensor(0.0)}
        return embedding, raw, torch.tensor(self.targets[idx])

# -------------------------------------------------------------
# Training loop
# -------------------------------------------------------------

def train():
    # Dummy read
    df = pd.read_csv(CONFIG["cgnn_oof_file"]) if os.path.exists(CONFIG["cgnn_oof_file"]) else pd.DataFrame()
    # For illustration – use zeros if file missing
    if df.empty:
        logging.warning("CGCNN OOF file missing – falling back to empty dataset.")
        df = pd.DataFrame({"material_id": [], "pred": [], "target": [], "band_gap": [], "bulk_modulus": []})
    cgnn_preds = df["pred"].values if "pred" in df.columns else np.zeros(len(df))
    dataset = PINNDataset(df, cgnn_preds)
    loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=True)

    model = PINN(CONFIG["hidden_dim"], CONFIG["output_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    criterion = nn.MSELoss()
    best_loss = float("inf")
    patience = CONFIG["patience"]
    counter = 0
    for epoch in range(1, CONFIG["num_epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        for emb, raw, target in loader:
            optimizer.zero_grad()
            pred = model(emb, raw)
            loss = criterion(pred, target)
            loss += model.physics_loss(pred, raw)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * target.size(0)
        epoch_loss /= len(dataset)
        logging.info(f"Epoch {epoch} – loss {epoch_loss:.4f}")
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), CONFIG["save_path"])
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                logging.info("Early stopping")
                break
    # Final evaluation – omitted for brevity
    logging.info("Training finished – model saved to %s", CONFIG["save_path"])   

if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
    train()
