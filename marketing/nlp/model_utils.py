import os
import torch
import torch.nn as nn

class OpenRatePredictor(nn.Module):
    def __init__(self, input_dim):
        super(OpenRatePredictor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

# Always use absolute path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "open_rate_model.pth")

model = OpenRatePredictor(input_dim=9)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()
