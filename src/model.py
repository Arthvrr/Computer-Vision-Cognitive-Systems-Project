import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, n_in=42, n_out=7, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, n_out),
        )

    def forward(self, x):
        return self.net(x)