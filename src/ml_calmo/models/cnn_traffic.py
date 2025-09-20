import torch
import torch.nn as nn

class TinyCNN(nn.Module):
    """
    Minimal CNN to estimate travel time factors from a tiny grid-like feature map.
    Demo-only; in practice you'd feed spatiotemporal traffic tensors.
    """
    def __init__(self, in_channels=1, channels=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1)),
        )
        self.head = nn.Linear(channels, 1)

    def forward(self, x):
        # x: [B, C, H, W]
        z = self.net(x).flatten(1)
        return torch.relu(self.head(z))

    def predict_factor(self, grid_tensor):
        with torch.no_grad():
            f = self.forward(grid_tensor)
        # Return multiplicative slowdown factor ~ [1.0, 1.5]
        return float(1.0 + min(0.5, f.item()))
