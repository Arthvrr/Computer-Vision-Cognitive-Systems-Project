import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, n_in=42, n_out=7, dropout=0.2, hidden=(128, 64)):
        super().__init__()
        layers = []
        for h in hidden:
            layers += [nn.Linear(n_in, h), nn.ReLU(), nn.Dropout(dropout)]
            n_in = h
        self.net = nn.Sequential(*layers, nn.Linear(n_in, n_out))

    def forward(self, x):
        return self.net(x)
