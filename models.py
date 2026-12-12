"""DeepBind/Basset-style 1D CNN for 101 bp DNA binding prediction (Section 2)."""
import torch
import torch.nn as nn


class RegCNN(nn.Module):
    """Small 1D CNN: Conv1d(4->64, k=15) -> MaxPool -> Conv1d(64->64, k=7) -> GlobalMaxPool -> MLP.

    forward(x) returns raw logits of shape (B, 1).
    predict_proba_tensor(x) returns sigmoid probabilities of shape (B, 1).
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 64, kernel_size=15, padding=7)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=4)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=7, padding=3)
        self.relu2 = nn.ReLU()
        self.fc1 = nn.Linear(64, 32)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool1(self.relu1(self.conv1(x)))
        h = self.relu2(self.conv2(h))
        h = h.amax(dim=-1)  # GlobalMaxPool over sequence length
        h = self.relu3(self.fc1(h))
        return self.fc2(h)

    @torch.no_grad()
    def predict_proba_numpy(self, x_onehot) -> "np.ndarray":
        """Predict P(bound) for (N, 4, L) numpy array."""
        self.eval()
        t = torch.from_numpy(x_onehot).float()
        probs = []
        for i in range(0, len(t), 512):
            logits = self.forward(t[i:i + 512])
            probs.append(torch.sigmoid(logits).squeeze(-1).cpu().numpy())
        import numpy as np
        return np.concatenate(probs, axis=0)
