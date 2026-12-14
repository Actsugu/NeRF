# 改用残差网络的 NeRFMLP
import torch
from torch import nn

# 正余弦位置编码的频率数
FREQ_P = 10
FREQ_D = 4

# 位置分支有 8 层，第 5 层输出与位置编码拼接后送入第 6 层。
HIDDEN_DIM = 256
COLOR_HIDDEN_DIM = 128


def positional_encoding(coords: torch.Tensor, num_freqs: int) -> torch.Tensor:
    # coords: [..., 3]
    bands = torch.arange(num_freqs, device=coords.device, dtype=coords.dtype)
    angles = coords.unsqueeze(-1) * (torch.pi * 2.0 ** bands)
    pairs = torch.stack((angles.sin(), angles.cos()), dim=-1)
    return pairs.flatten(start_dim=-3)


class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.relu = nn.ReLU()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.relu(h + self.layers(h))


class NeRFMLP(nn.Module):
    def __init__(
        self,
        position_dim=3 * 2 * FREQ_P,
        direction_dim=3 * 2 * FREQ_D,
        hidden_dim=HIDDEN_DIM,
        color_hidden_dim=COLOR_HIDDEN_DIM,
    ):
        super().__init__()

        self.position_before_skip = nn.Sequential(
            nn.Linear(position_dim, hidden_dim),  # 第 1 层
            nn.ReLU(),
            ResidualBlock(hidden_dim),           # 第 2、3 层
            ResidualBlock(hidden_dim),           # 第 4、5 层
        )

        self.position_after_skip = nn.Sequential(
            nn.Linear(position_dim + hidden_dim, hidden_dim),  # 第 6 层
            nn.ReLU(),
            ResidualBlock(hidden_dim),                        # 第 7、8 层
        )

        self.density_head = nn.Linear(hidden_dim, 1)
        self.feature_head = nn.Linear(hidden_dim, hidden_dim)

        self.color_head = nn.Sequential(
            nn.Linear(hidden_dim + direction_dim, color_hidden_dim),
            nn.ReLU(),
            nn.Linear(color_hidden_dim, 3),
            nn.Sigmoid(),
        )

    def forward(self, x, d):
        x_encoded = positional_encoding(x, FREQ_P)
        d_encoded = positional_encoding(d, FREQ_D)

        h = self.position_before_skip(x_encoded)
        h = torch.cat((x_encoded, h), dim=-1)
        h = self.position_after_skip(h)

        # 体密度 sigma 表示光线经过三维位置 x 附近时，每单位距离的衰减强度。
        sigma = torch.relu(self.density_head(h))
        rgb = self.color_head(torch.cat((self.feature_head(h), d_encoded), dim=-1))

        return rgb, sigma
