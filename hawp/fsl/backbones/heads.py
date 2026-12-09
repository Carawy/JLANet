"""Prediction heads used by the canonical HAWP and JLANet backbones."""

import torch
from torch import nn


class MultitaskHead(nn.Module):
    def __init__(self, input_channels, num_class, head_size):
        super().__init__()
        hidden_channels = input_channels // 4
        output_channels = sum(head_size, [])
        self.heads = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(input_channels, hidden_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels, channels, kernel_size=1),
            )
            for channels in output_channels
        )
        assert num_class == sum(output_channels)

    def forward(self, x):
        return torch.cat([head(x) for head in self.heads], dim=1)
