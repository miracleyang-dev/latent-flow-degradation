import math

import torch
from torch import Tensor, nn


class ConditionalBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int, embedding: int):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(4, inputs), nn.SiLU(), nn.Conv2d(inputs, outputs, 3, padding=1))
        self.condition = nn.Linear(embedding, outputs)
        self.second = nn.Sequential(nn.GroupNorm(4, outputs), nn.SiLU(), nn.Conv2d(outputs, outputs, 3, padding=1))
        self.skip = nn.Identity() if inputs == outputs else nn.Conv2d(inputs, outputs, 1)

    def forward(self, state: Tensor, condition: Tensor) -> Tensor:
        hidden = self.first(state) + self.condition(condition)[:, :, None, None]
        return self.skip(state) + self.second(hidden)


class ConditionalUNet(nn.Module):
    def __init__(self, channels: int, width: int):
        super().__init__()
        if width < 4 or width % 4:
            raise ValueError("width must be a positive multiple of four")
        embedding = 2 * width
        frequencies = 2 * math.pi * torch.logspace(0, 2, width // 2)
        self.register_buffer("frequencies", frequencies)
        self.time = nn.Sequential(nn.Linear(width, embedding), nn.SiLU(), nn.Linear(embedding, embedding))
        self.label = nn.Embedding(10, embedding)
        self.stem = nn.Conv2d(channels, width, 3, padding=1)
        self.encoder = ConditionalBlock(width, width, embedding)
        self.down = nn.Conv2d(width, 2 * width, 4, stride=2, padding=1)
        self.middle = ConditionalBlock(2 * width, 2 * width, embedding)
        self.up = nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(2 * width, width, 3, padding=1))
        self.decoder = ConditionalBlock(2 * width, width, embedding)
        self.output = nn.Sequential(nn.GroupNorm(4, width), nn.SiLU(), nn.Conv2d(width, channels, 3, padding=1))

    def forward(self, state: Tensor, time: Tensor, labels: Tensor) -> Tensor:
        angles = time.reshape(-1, 1) * self.frequencies
        condition = self.time(torch.cat([angles.sin(), angles.cos()], dim=-1)) + self.label(labels)
        skip = self.encoder(self.stem(state), condition)
        hidden = self.middle(self.down(skip), condition)
        return self.output(self.decoder(torch.cat([self.up(hidden), skip], dim=1), condition)).float()
