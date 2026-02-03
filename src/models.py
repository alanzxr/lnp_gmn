"""Model training utilities (PyTorch) - multi-output regressor.

Predicts multiple targets (efficacy, toxicity, specificity) jointly.
"""
from typing import Tuple
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class MLPRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 128, output_dim: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, output_dim)
        )

    def forward(self, x):
        return self.net(x)


def train_model(X, y, epochs: int = 50, batch_size: int = 32, lr: float = 1e-3) -> Tuple[MLPRegressor, dict]:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    ds = TensorDataset(X, y)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = MLPRegressor(input_dim=X.shape[1], output_dim=y.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    history = {'loss': []}
    for ep in range(epochs):
        epoch_loss = 0.0
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * xb.size(0)
        epoch_loss /= len(ds)
        history['loss'].append(epoch_loss)

    return model, history
