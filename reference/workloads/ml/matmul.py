"""The supported initial PyTorch model, not a generic model importer."""

import torch


class Matmul(torch.nn.Module):
    def forward(self, a, b):
        return torch.matmul(a, b)
