# 将 x 的频率从固定改为可学习
# 把固定频率 2^k·π 换成可学习矩阵 B
# 参考 Learnable Fourier Features (Li et al. 2021)
import torch
from torch import nn

# 超参数
# 正余弦位置编码的频率数
# 论文中位置的频率数为 10 ，方向的频率数为 4
# 位置编码让 NeRF 更容易学到随坐标快速变化的细节。
# 更大的频率让模型更容易表达更细的变化，但训练图像得有足够的信息来约束这些变化。
FREQ_P = 10
FREQ_D = 4

# 模型架构
# 论文中的 NeRF 由 8 层 MLP 构成
# 位置的隐藏层维度均为 256，色彩的隐藏层维度为 128
# 第 5 层的输出与 x 的位置编码拼接，再送入第 6 层
HIDDEN_DIM = 256
COLOR_HIDDEN_DIM = 128

# 原始 NeRF 的正余弦位置编码
def positional_encoding(coords: torch.Tensor, num_freqs: int) -> torch.Tensor:
    # coords: [..., 3]
    bands = torch.arange(num_freqs, device=coords.device, dtype=coords.dtype)
    angles = coords.unsqueeze(-1) * (torch.pi * 2.0 ** bands)
    pairs = torch.stack((angles.sin(), angles.cos()), dim=-1)
    return pairs.flatten(start_dim=-3)


# 把频率写成可学习矩阵 B（[3L, 3]），每一行是一个三维频率向量，
# 幅值和方向都可以学

class FourierEncoding(nn.Module):
    def __init__(self, num_freqs: int, in_dim: int = 3,):
        super().__init__()
        self.num_freqs = num_freqs
        self.in_dim = in_dim

        bands = torch.arange(num_freqs, dtype=torch.float32)
        freqs = torch.pi * 2.0 ** bands
        B0 = torch.zeros(in_dim, num_freqs, in_dim)
        for axis in range(in_dim):
            B0[axis, :, axis] = freqs
        B0 = B0.reshape(in_dim * num_freqs, in_dim)
        self.register_buffer("B0", B0, persistent=False)

        self.B = nn.Parameter(B0.clone())


    @property
    def out_dim(self) -> int:
        return 2 * self.in_dim * self.num_freqs

    def matrix(self) -> torch.Tensor:
        return self.B


    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        angles = (coords.unsqueeze(-2) * self.matrix()).sum(dim=-1)  # [..., 3L]
        pairs = torch.stack((angles.sin(), angles.cos()), dim=-1)    # [..., 3L, 2]
        return pairs.flatten(start_dim=-2)

class NeRFMLP(nn.Module):
    def __init__(
        self,
        position_dim = 3 * 2 * FREQ_P,
        direction_dim = 3 * 2 * FREQ_D,
        hidden_dim = HIDDEN_DIM,
        color_hidden_dim = COLOR_HIDDEN_DIM,
    ):
        super().__init__()

        self.position_encoder = FourierEncoding(FREQ_P)
        assert position_dim == self.position_encoder.out_dim

        self.position_before_skip = nn.Sequential(
            nn.Linear(position_dim, hidden_dim),  # 第 1 层
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),    # 第 2 层
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),    # 第 3 层
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),    # 第 4 层
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),    # 第 5 层
            nn.ReLU(),
        )

        self.position_after_skip = nn.Sequential(
            nn.Linear(position_dim + hidden_dim, hidden_dim),  # 第 6 层
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),                 # 第 7 层
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),                 # 第 8 层
            nn.ReLU(),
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

        x_encoded = self.position_encoder(x)
        d_encoded = positional_encoding(d, FREQ_D)
        
        h = self.position_before_skip(x_encoded)
        h = torch.cat((x_encoded, h), dim=-1)
        h = self.position_after_skip(h)

        # 体密度 sigma 表示光线经过三维位置 x 附近时，每单位距离的衰减强度
        sigma = torch.relu(self.density_head(h))
        rgb = self.color_head(torch.cat((self.feature_head(h), d_encoded), dim=-1))

        return rgb, sigma
