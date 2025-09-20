import torch
import torch.nn as nn

class TinyLSTM(nn.Module):
    """
    Minimal LSTM to forecast arrival rates [lambda_priority(t), lambda_regular(t)] from a univariate series.
    This tiny net is for the demo only.
    """
    def __init__(self, input_size=1, hidden_size=32, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, 2)  # predict [lambda_priority, lambda_regular]

    def forward(self, x):
        # x: [B, T, 1]
        o, _ = self.lstm(x)
        h = o[:, -1, :]
        return torch.relu(self.head(h))

    def predict(self, history_tensor):
        with torch.no_grad():
            out = self.forward(history_tensor)
        lam_p = float(out[0,0].item())
        lam_r = float(out[0,1].item())
        # Keep within reasonable bands
        return max(0.1, lam_p), max(0.5, lam_r)
